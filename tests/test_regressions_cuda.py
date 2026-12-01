"""Small, weight-free correctness checks; run on an idle CUDA GPU.

These are correctness tests, not benchmarks. The reference kernels use one
valid launch configuration per operation to avoid an exhaustive autotune sweep.
"""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class KernelRegressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import monarch_rt
        from monarch_rt import _inference
        from monarch_rt.triton import al_cl_y, z
        from tests.reference import monarch_attn_ref_op
        cls.attention, cls.inference = monarch_rt, _inference
        cls.reference_op = staticmethod(monarch_attn_ref_op)
        cls.saved_configs = []
        for kernel in (al_cl_y._al_cl_y_fwd, al_cl_y._al_cl_y_bwd,
                       z._z_fwd, z._z_bwd, z._z_bwd_preprocess):
            cls.saved_configs.append((kernel, kernel.configs))
            kernel.configs = [kernel.configs[0]]

    @classmethod
    def tearDownClass(cls):
        for kernel, configs in cls.saved_configs:
            kernel.configs = configs

    def setUp(self):
        torch.manual_seed(123)

    def tensors(self, batch=1, frames=2, h=16, w=16, dim=128):
        return [torch.randn(batch, frames*h*w, 2, dim, device="cuda", dtype=torch.bfloat16)
                for _ in range(3)]

    def reference_output(self, q, k, v, ft=1, hr=1, wr=1, h=16, w=16):
        from monarch_rt._layout import _get_rearrange_fns
        rearrange, restore = _get_rearrange_fns(q, ft, hr, wr, h, w)
        return restore(self.reference_op(
            rearrange(q).float(), rearrange(k).float(), rearrange(v).float(), q.shape[-1]**-0.5))

    def assert_relative_close(self, actual, expected, tolerance=0.025):
        self.assertTrue(actual.isfinite().all())
        error = (actual.float()-expected.float()).norm() / expected.float().norm().clamp_min(1e-9)
        self.assertLess(error.item(), tolerance)

    def test_cuda_extension_is_available(self):
        # Fail explicitly if the optional CUDA implementation was never tested.
        self.assertIsNotNone(self.inference._cuda.load())

    def test_fast_layouts_and_triton_fallback(self):
        for use_cuda in ("1", "0"):
            for ft, hr, wr in ((1,1,1), (1,2,1), (1,2,4), (2,1,1)):
                with self.subTest(cuda=use_cuda, layout=(ft,hr,wr)), torch.no_grad(), patch.dict(
                    os.environ, {"MONARCH_FAST_CUDA": use_cuda, "MONARCH_ATTN_BACKEND": "auto"}
                ):
                    q,k,v = self.tensors()
                    out = self.attention.monarch_attn(q,k,v,ft,hr,wr,16,16)
                    self.assert_relative_close(out,self.reference_output(q,k,v,ft,hr,wr))

    def test_noncontiguous_batched_cache_and_chunking(self):
        q,k,v = self.tensors(batch=2, frames=1)
        capacity = 3*16*16
        cache_k = torch.zeros(2,capacity,2,128,device="cuda",dtype=q.dtype)
        cache_v = torch.zeros_like(cache_k)
        with torch.no_grad():
            self.attention.monarch_attn_with_kv_cache(q,cache_k[:,:256],cache_v[:,:256],k,v,
                                                     0,256,1,1,1,16,16)
            q2,k2,v2 = self.tensors(batch=2, frames=1)
            actual = self.attention.monarch_attn_with_kv_cache(
                q2,cache_k[:,:512],cache_v[:,:512],k2,v2,256,512,1,1,1,16,16)
            self.assert_relative_close(actual,self.reference_output(q2,torch.cat((k,k2),1),torch.cat((v,v2),1)))
            torch.testing.assert_close(cache_k[:,:512],torch.cat((k,k2),1))
            q,k,v=self.tensors(batch=2)
            full=self.attention.monarch_attn(q,k,v,1,1,1,16,16)
            with patch.dict(os.environ,{"MONARCH_FAST_Q_FRAME_CHUNK":"1"}):
                chunked=self.attention.monarch_attn(q,k,v,1,1,1,16,16)
            torch.testing.assert_close(full,chunked,rtol=0.01,atol=0.002)

    def test_different_cache_strides(self):
        q,k,v=self.tensors(batch=2,frames=1)
        kc=torch.zeros(2,512,2,128,device="cuda",dtype=q.dtype)[:,:256]
        vc=torch.zeros(2,768,2,128,device="cuda",dtype=q.dtype)[:,:256]
        with torch.no_grad():
            output=self.attention.monarch_attn_with_kv_cache(q,kc,vc,k,v,0,256,1,1,1,16,16)
            self.assert_relative_close(output,self.reference_output(q,k,v))
            torch.testing.assert_close(kc,k)
            torch.testing.assert_close(vc,v)

    def test_compile_forward_and_cache_mutations(self):
        def ordinary(q,k,v):
            return self.attention.monarch_attn(q,k,v,1,1,1,16,16)
        def cached(q,kc,vc,k,v,start,end):
            return self.attention.monarch_attn_with_kv_cache(q,kc,vc,k,v,start,end,1,1,1,16,16)
        compiled = torch.compile(ordinary, fullgraph=True, mode="max-autotune-no-cudagraphs")
        compiled_cache = torch.compile(cached, fullgraph=True, mode="max-autotune-no-cudagraphs")
        with torch.no_grad():
            for frames in (1,2):
                q,k,v=self.tensors(frames=frames)
                torch.testing.assert_close(compiled(q,k,v),ordinary(q,k,v))
            kc=torch.zeros_like(k);vc=torch.zeros_like(v)
            out=compiled_cache(q,kc,vc,k,v,0,k.shape[1])
            torch.testing.assert_close(kc,k)
            torch.testing.assert_close(vc,v)
            torch.testing.assert_close(out,ordinary(q,k,v))

    def test_training_keeps_triton_backward(self):
        q,k,v=[t.requires_grad_() for t in self.tensors(dim=64)]
        qref,kref,vref=[t.detach().float().requires_grad_() for t in (q,k,v)]
        with patch.object(self.inference,"monarch_attn",side_effect=AssertionError("inference used for training")):
            actual=self.attention.monarch_attn(q,k,v,1,1,1,16,16)
        expected=self.reference_output(qref,kref,vref)
        self.assert_relative_close(actual,expected)
        grad=torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad.float())
        for a,b in zip((q,k,v),(qref,kref,vref)):
            self.assert_relative_close(a.grad,b.grad,tolerance=0.05)

    def test_cached_training_gradients(self):
        q,k,v=[t.requires_grad_() for t in self.tensors(frames=1,dim=64)]
        old_k,old_v=[torch.randn_like(k) for _ in range(2)]
        kc=torch.cat((old_k,torch.zeros_like(k)),1)
        vc=torch.cat((old_v,torch.zeros_like(v)),1)
        qr,kr,vr=[t.detach().float().requires_grad_() for t in (q,k,v)]
        with patch.object(self.inference,"monarch_attn_with_kv_cache",side_effect=AssertionError("inference used for training")):
            actual=self.attention.monarch_attn_with_kv_cache(q,kc,vc,k,v,256,512,1,1,1,16,16)
        expected=self.reference_output(qr,torch.cat((old_k.float(),kr),1),torch.cat((old_v.float(),vr),1))
        self.assert_relative_close(actual,expected)
        grad=torch.randn_like(actual)
        actual.backward(grad);expected.backward(grad.float())
        for a,b in zip((q,k,v),(qr,kr,vr)):
            self.assert_relative_close(a.grad,b.grad,tolerance=0.05)

    def test_small_models_train_with_checkpointing(self):
        from wan.modules.causal_model import CausalWanModel
        from wan.modules.model import WanModel
        for model_type in (CausalWanModel,WanModel):
            with self.subTest(model=model_type.__name__):
                model=model_type(in_dim=4,out_dim=4,dim=256,ffn_dim=512,num_heads=2,
                                 num_layers=1,freq_dim=32,text_dim=64,text_len=8).cuda().bfloat16()
                model.monarch_args={"enable":True,"num_iters":1}
                model.gradient_checkpointing=True
                with torch.no_grad():
                    model.head.head.weight.normal_(std=0.02)
                x=torch.randn(1,4,2,16,16,device="cuda",dtype=torch.bfloat16,requires_grad=True)
                t=torch.full((1,2) if model_type is CausalWanModel else (1,),500.,device="cuda")
                context=torch.randn(1,4,64,device="cuda",dtype=torch.bfloat16)
                output=model(x,t,context,seq_len=128)
                self.assertEqual(output.shape,x.shape)
                output.float().square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertGreater(model.blocks[0].self_attn.q.weight.grad.float().norm().item(),0)
                if model_type is WanModel:
                    with torch.no_grad():
                        features=model._forward_classify(x.detach(),t,context,seq_len=128,
                                                         register_tokens=None,cls_pred_branch=None)
                    self.assertEqual(features.shape,(1,64,2,16,16))
                    self.assertTrue(features.isfinite().all())

    def test_dense_causal_zero_padding_and_changing_lengths(self):
        from wan.modules.causal_model import CausalWanModel
        model=CausalWanModel(in_dim=4,out_dim=4,dim=256,ffn_dim=512,num_heads=2,
                            num_layers=1,freq_dim=32,text_dim=64,text_len=8,qk_norm=False).cuda().bfloat16()
        context=torch.randn(1,4,64,device="cuda",dtype=torch.bfloat16)
        with torch.no_grad():
            for frames in (2,1):
                x=torch.randn(1,4,frames,16,16,device="cuda",dtype=torch.bfloat16)
                t=torch.full((1,frames),500.,device="cuda")
                output=model(x,t,context,seq_len=frames*64)
                self.assertEqual(output.shape,x.shape)
                self.assertTrue(torch.isfinite(output).all())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class ModelRegressionTest(unittest.TestCase):
    def test_rope_matches_complex_reference_and_inference(self):
        from wan.modules.model import rope_params,build_cos_sin_cache_3d,apply_rope_video_tokens
        for is_neox in (False,True):
            for dtype in (torch.float32,torch.bfloat16):
                with self.subTest(neox=is_neox,dtype=dtype):
                    torch.manual_seed(41)
                    freqs=[rope_params(32,d) for d in (44,42,42)]
                    cache=build_cos_sin_cache_3d(*freqs,2,3,4,2,start_frame=5)
                    q=torch.randn(2,24,2,128,device="cuda",dtype=dtype,requires_grad=True)
                    k=torch.randn_like(q,requires_grad=True)
                    actual,_=apply_rope_video_tokens(q,k,cache,is_neox=is_neox)
                    cis=torch.cat([freqs[0][5:7,None,None,:].expand(2,3,4,-1),
                                   freqs[1][None,:3,None,:].expand(2,3,4,-1),
                                   freqs[2][None,None,:4,:].expand(2,3,4,-1)],-1).reshape(1,24,1,64).to(q.device)
                    qr=q.float()
                    pairs=torch.stack((qr[...,:64],qr[...,64:]),-1) if is_neox else qr.reshape(2,24,2,64,2)
                    rotated=torch.view_as_real(torch.view_as_complex(pairs.contiguous())*cis)
                    expected=(torch.cat((rotated[...,0],rotated[...,1]),-1) if is_neox else rotated.flatten(-2)).to(dtype)
                    torch.testing.assert_close(actual,expected,atol=0.016 if dtype==torch.bfloat16 else 1e-6,rtol=0.008 if dtype==torch.bfloat16 else 1e-6)
                    grad=torch.randn_like(actual)
                    ga,=torch.autograd.grad(actual,q,grad,retain_graph=True)
                    ge,=torch.autograd.grad(expected,q,grad)
                    torch.testing.assert_close(ga,ge,atol=0.016 if dtype==torch.bfloat16 else 1e-6,rtol=0.008 if dtype==torch.bfloat16 else 1e-6)
                    if dtype==torch.bfloat16:
                        with torch.no_grad():
                            fused,_=apply_rope_video_tokens(q.detach().clone(),k.detach().clone(),cache,is_neox=is_neox)
                        torch.testing.assert_close(fused,actual,atol=0.016,rtol=0.008)

    def test_bidirectional_inference_runs_all_steps(self):
        from pipeline.bidirectional_inference import BidirectionalInferencePipeline
        class Generator(torch.nn.Module):
            def __init__(self):
                super().__init__();self.calls=[]
            def forward(self,noisy_image_or_video,conditional_dict,timestep):
                self.calls.append(timestep[0,0].item())
                return None,torch.full_like(noisy_image_or_video,len(self.calls)/10)
        for steps in ([1000],[1000,750,500,250]):
            pipeline=BidirectionalInferencePipeline.__new__(BidirectionalInferencePipeline)
            torch.nn.Module.__init__(pipeline)
            pipeline.generator=Generator()
            pipeline.text_encoder=lambda **kw:{}
            pipeline.vae=SimpleNamespace(decoder=lambda x:x)
            pipeline.scheduler=SimpleNamespace(add_noise=lambda x,noise,t:x)
            pipeline.denoising_step_list=torch.tensor(steps)
            _,latents=pipeline.inference(torch.zeros(1,2,1,2,2),["test"],return_latents=True)
            self.assertEqual(pipeline.generator.calls,steps)
            torch.testing.assert_close(latents,torch.full_like(latents,len(steps)/10))

    def test_ema_validation_swaps_pipeline_and_restores_after_error(self):
        from trainer.diffusion import Trainer as DiffusionTrainer
        from trainer.distillation import Trainer as DMDTrainer
        for trainer_type in (DiffusionTrainer,DMDTrainer):
            trainer=trainer_type.__new__(trainer_type)
            regular,ema=object(),object()
            trainer.model=SimpleNamespace(generator=regular)
            trainer.val_pipeline=SimpleNamespace(generator=regular)
            trainer.generator_ema=SimpleNamespace(ema_model=ema)
            with self.assertRaises(RuntimeError):
                with trainer.use_generator_ema():
                    self.assertIs(trainer.val_pipeline.generator,ema)
                    self.assertIs(trainer.model.generator,ema)
                    raise RuntimeError("test restoration")
            self.assertIs(trainer.model.generator,regular)
            self.assertIs(trainer.val_pipeline.generator,regular)

    def test_diffusion_accumulation_matches_mean_batch_gradient(self):
        from trainer.diffusion import Trainer
        trainer=Trainer.__new__(Trainer)
        parameter=torch.nn.Parameter(torch.tensor(0.))
        trainer.model=SimpleNamespace(generator=SimpleNamespace(
            clip_grad_norm_=lambda n:torch.nn.utils.clip_grad_norm_([parameter],n)))
        trainer.generator_optimizer=torch.optim.SGD([parameter],lr=0.1)
        trainer._compute_generator_loss=lambda batch:(parameter-batch)**2
        trainer.accumulation_steps=2;trainer.dataloader=iter([torch.tensor(3.)])
        trainer.max_grad_norm=100.;trainer.generator_ema=None;trainer.step=1
        trainer.device="cpu";trainer.is_main_process=False
        trainer.config=SimpleNamespace(ema_start_step=200,gc_interval=100)
        trainer.train_one_step(torch.tensor(1.))
        torch.testing.assert_close(parameter,torch.tensor(0.4))
        self.assertEqual(trainer.step,2)

    def test_dmd_scales_both_accumulated_losses(self):
        from trainer.distillation import Trainer
        trainer=Trainer.__new__(Trainer)
        generator=torch.nn.Parameter(torch.tensor(2.))
        critic=torch.nn.Parameter(torch.tensor(3.))
        trainer.config=SimpleNamespace(i2v=False,image_or_video_shape=[1,2,1,2,2],negative_prompt="")
        trainer.model=SimpleNamespace(
            eval=lambda:None,text_encoder=lambda **kwargs:{"embeds":torch.zeros(1)},
            generator_loss=lambda **kwargs:(generator.square(),{}),
            critic_loss=lambda **kwargs:(critic.square(),{}))
        trainer.accumulation_steps=4;trainer.step=1
        for _ in range(4):
            trainer.fwdbwd_one_step({"prompts":["test"]},True)
            trainer.fwdbwd_one_step({"prompts":["test"]},False)
        torch.testing.assert_close(generator.grad,torch.tensor(4.))
        torch.testing.assert_close(critic.grad,torch.tensor(6.))


if __name__ == "__main__":
    unittest.main()
