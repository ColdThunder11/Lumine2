"""Exercise the real mixed-checkpoint loader and execution branches on CPU fixtures."""
import unittest


class NVFP4EngineTests(unittest.TestCase):
    def test_mixed_loader_and_execution_branches(self):
        import ast, gc, json, sys, tempfile
        from pathlib import Path
        from types import SimpleNamespace
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root))
        from sash.kernels.nvfp4 import quantize_nvfp4
        from sash.quant_checkpoint import NVFP4_FORMAT
        source = (root / 'sash/engine.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        names = {'W', '_Checkpoint', 'load_weights', '_layer_prefill_step', 'layer_decode', 'decode_trunk_forward'}
        subset = ast.Module(body=[n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names], type_ignores=[])
        weights = {}
        def bf(key, shape):
            weights[key] = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(shape).to(torch.bfloat16) / 100

        def fp(prefix, n=16, k=16, scale=0.125, row=False):
            weights[prefix+'.qweight'] = torch.linspace(-2, 2, n*k).reshape(n,k).to(torch.float8_e4m3fn).view(torch.uint8)
            weights[prefix+'.scale'] = torch.linspace(.01,.03,n) if row else torch.tensor([scale],dtype=torch.float32)

        for key in ['model.language_model.norm.weight', 'mtp.pre_fc_norm_hidden.weight', 'mtp.pre_fc_norm_embedding.weight', 'mtp.layers.0.input_layernorm.weight', 'mtp.layers.0.post_attention_layernorm.weight', 'mtp.norm.weight']:
            bf(key,(16,))
        fp('model.language_model.embed_tokens',32,row=True)
        fp('lm_head',32)
        for i in range(2):
            lp=f'model.language_model.layers.{i}.'
            bf(lp+'input_layernorm.weight',(16,)); bf(lp+'post_attention_layernorm.weight',(16,))
            for proj in ['gate_proj','up_proj','down_proj']:
                n,k=(16,32) if proj=='down_proj' else (32,16)
                q=quantize_nvfp4(torch.linspace(-1,1,n*k).reshape(n,k))
                weights[lp+'mlp.'+proj+'.qweight']=q.packed
                weights[lp+'mlp.'+proj+'.weight_scale']=q.block_scale
                weights[lp+'mlp.'+proj+'.weight_scale_2']=q.global_scale
            if i==0:
                for proj,n,k,scale in [('q_proj',32,16,.1),('k_proj',8,16,.2),('v_proj',8,16,.3),('o_proj',16,16,.4)]: fp(lp+'self_attn.'+proj,n,k,scale=scale)
                bf(lp+'self_attn.q_norm.weight',(8,)); bf(lp+'self_attn.k_norm.weight',(8,))
            else:
                dp=lp+'linear_attn.'
                bf(dp+'conv1d.weight',(32,1,4)); bf(dp+'A_log',(2,)); bf(dp+'dt_bias',(2,)); bf(dp+'norm.weight',(8,))
                for proj,n,k,scale in [('in_proj_qkv',32,16,.05),('in_proj_z',16,16,.1),('in_proj_b',2,16,.15),('in_proj_a',2,16,.2),('out_proj',16,16,.25)]: fp(dp+proj,n,k,scale=scale)
        fp('mtp.fc',16,32)
        for proj,n,k,scale in [('q_proj',32,16,.2),('k_proj',8,16,.4),('v_proj',8,16,.6),('o_proj',16,16,.8)]: fp('mtp.layers.0.self_attn.'+proj,n,k,scale=scale)
        bf('mtp.layers.0.self_attn.q_norm.weight',(8,)); bf('mtp.layers.0.self_attn.k_norm.weight',(8,))
        for proj in ['gate_proj','up_proj','down_proj']: fp('mtp.layers.0.mlp.'+proj,32 if proj!='down_proj' else 16,16 if proj!='down_proj' else 32)
        bf('model.visual.patch_embed.proj.weight',(16,3,1,2,2)); bf('model.visual.patch_embed.proj.bias',(16,))
        fp('model.visual.pos_embed',4)
        for norm in ['norm1','norm2']:
            for suffix in ['weight','bias']: bf('model.visual.blocks.0.'+norm+'.'+suffix,(16,))
        for proj,n,k in [('attn.qkv',48,16),('attn.proj',16,16),('mlp.linear_fc1',32,16),('mlp.linear_fc2',16,32)]:
            fp('model.visual.blocks.0.'+proj,n,k); bf('model.visual.blocks.0.'+proj+'.bias',(n,))
        for suffix in ['weight','bias']: bf('model.visual.merger.norm.'+suffix,(16,))
        for proj,n,k in [('linear_fc1',64,64),('linear_fc2',16,64)]:
            fp('model.visual.merger.'+proj,n,k); bf('model.visual.merger.'+proj+'.bias',(n,))
        meta={'format':NVFP4_FORMAT,'mlp_quant':{'data':'fp4_e2m1_packed_low_nibble_first','group_size':16,'block_scale':'fp8_e4m3fn_as_uint8_linear_N_by_K_over_16_not_cutlass_swizzled','global_scale':'float32','layers':2,'projections':['gate_proj','up_proj','down_proj']},'sensitive_linear_quant':{'data':'fp8_e4m3fn_as_uint8','scale':'float32_per_tensor'},'embedding_quant':{'data':'fp8_e4m3fn_as_uint8','scale':'float32_per_row'}}
        cfg={'text_config':{'hidden_size':16,'intermediate_size':32,'num_hidden_layers':2,'vocab_size':32,
                            'num_attention_heads':2,'num_key_value_heads':1,'head_dim':8,
                            'layer_types':['full_attention','linear_attention'],
                            'linear_key_head_dim':8,'linear_value_head_dim':8,
                            'linear_num_key_heads':1,'linear_num_value_heads':2,'linear_conv_kernel_dim':4},
             'vision_config':{'hidden_size':16,'num_heads':2,'depth':1,'spatial_merge_size':2,
                              'intermediate_size':32,'in_channels':3,'temporal_patch_size':1,
                              'patch_size':2,'num_position_embeddings':4,'out_hidden_size':16}}
        class NoPinned: pass
        def no_quant(*args): raise AssertionError('Already-quantized FP8 must not be requantized')
        ns={'torch':torch,'Path':Path,'gc':gc,'safe_open':safe_open,'F':torch.nn.functional,'TP_SIZE':1,'TP_RANK':0,'DEVICE':'cpu','DTYPE':torch.bfloat16,'USE_AMPERE_QUANT':False,'N_LAYERS':2,'ATTN_LAYERS':{0},'DN_KEY_HEADS':1,'DN_VAL_HEADS':2,'DN_DIM':8,'VOCAB':32,'config':SimpleNamespace(get_bool=lambda k:False,get_str=lambda k:'reference'),'_ARCH_PROFILE':SimpleNamespace(supports_nvfp4=False),'PinnedFP8Embedding':NoPinned,'_load_draft_head':lambda *a,**kw:None,'shard_gdn_qkv':lambda x,*a:x,'fp8_quant_w_tensor':no_quant,'fp8_quant_w':no_quant}
        exec(compile(subset,'engine_subset','exec'),ns)
        with tempfile.TemporaryDirectory(prefix='lumine2-engine-cpu-') as directory:
            root=Path(directory)
            (root/'config.json').write_text(json.dumps(cfg),encoding='utf-8')
            (root/'lumine2_nvfp4_quant_config.json').write_text(json.dumps(meta),encoding='utf-8')
            save_file(weights,str(root/'model.safetensors'))
            w=ns['load_weights'](root)
            assert w.use_nvfp4 and not w.use_ampere_quant
            assert torch.equal(w.embed_fp8.view(torch.uint8),weights['model.language_model.embed_tokens.qweight'])
            assert torch.equal(w.lm_fp8.view(torch.uint8),weights['lm_head.qweight'])
            assert torch.allclose(w.layers[0].qkv_s,torch.cat([torch.full((1,n),s) for n,s in [(32,.1),(8,.2),(8,.3)]],dim=1))
            assert torch.allclose(w.layers[1].in_s,torch.cat([torch.full((1,n),s) for n,s in [(32,.05),(16,.1),(2,.15),(2,.2)]],dim=1))
            assert not hasattr(w.layers[0],'gateup_fp8')
            assert w.layers[0].gate_nvfp4.packed.dtype==torch.uint8
            assert w.mtp.gateup_fp8.dtype==torch.float8_e4m3fn
            assert w.vit.blocks[0].qkv_s.numel()==1
            assert w.vit.blocks[0].fc2_fp8.shape==(16,128)
            expected=(weights['model.visual.pos_embed.qweight'].view(torch.float8_e4m3fn).float()*.125).bfloat16()
            assert torch.equal(w.vit.pos_emb,expected)
            try: ns['load_weights'](root,tp_size=2)
            except NotImplementedError: pass
            else: raise AssertionError('TP2 mixed checkpoint was accepted')
            print('CPU miniature loader: FP8 bytes, qkv/GDN scales, packed MLP, MTP, ViT, position embedding, TP1 restriction PASS')

        # Run the actual branch bodies with CPU activations and narrow kernel stubs.
        calls=[]
        def add_norm(x,r,n): x.add_(r); return x.clone()
        def fp8_norm(x,n): return x.clone(), torch.ones(x.numel()//x.shape[-1],1)
        def add_fp8_norm(x,r,n): x.add_(r); return fp8_norm(x,n)
        def mlp(x,lw,mode):
            assert mode=='reference' and x.dtype==torch.bfloat16
            calls.append('nvfp4')
            return torch.full_like(x,.25)
        ns.update({'gemma_rms_norm':lambda x,n:x.clone(),'fused_add_gemma_rms_norm':add_norm,'fused_rms_norm_fp8':fp8_norm,'fused_add_rms_norm_fp8':add_fp8_norm,'_nvfp4_mlp':mlp,'attn_prefill':lambda *a,**kw:torch.zeros_like(a[0]),'dn_prefill':lambda *a,**kw:torch.zeros_like(a[0]),'attn_decode':lambda h,*a:h*0,'dn_decode_spec_t4':lambda h,*a:h*0})
        ex=SimpleNamespace(w=w)
        for i,lw in enumerate(w.layers):
            x=torch.zeros(1,4,16,dtype=torch.bfloat16)
            result=ns['_layer_prefill_step'](x,None,None,None,lw,ex,i,None,None,0,True)
            assert result[1:]==(None,None) and torch.equal(result[0],torch.full_like(x,.25))
            _,down=ns['layer_decode'](x,None,lw,ex,i,None,None)
            assert torch.equal(down,torch.full_like(x,.25))
        assert len(calls)==4
        print('CPU prefill + ordinary decode: both attention/GDN layers dispatch NVFP4 PASS')

        # Fused decode exercises the attention FP8 path before NVFP4 and next-layer FP8 norm.
        attn=SimpleNamespace(norm1=None,norm2=None,qn=None,kn=None,qkv_fp8=None,qkv_s=None,o_fp8=None,o_s=None)
        fw=SimpleNamespace(use_nvfp4=True,nvfp4_mode='reference',layers=[attn,attn],norm=None)
        fex=SimpleNamespace(capturing=False,kv_seq=None,kv_backend=SimpleNamespace(decode_attn=lambda *a:torch.zeros(1,4,1,4,dtype=torch.bfloat16)))
        ns.update({'ATTN_LAYERS':{0,1},'LOCAL_Q_HEADS':1,'LOCAL_KV_HEADS':1,'HEAD_DIM':4,'ROT_DIMS':2,'LOCAL_DN_KEY_HEADS':1,'is_fused_fp8_decode_enabled':lambda d:True,'gemma_rms_norm_fp8_row':lambda x,n:(x.reshape(4,16),torch.ones(4)),'fp8a_decode_gemm':lambda *a:torch.zeros(4,16,dtype=torch.bfloat16),'fused_qk_norm_rope':lambda *a,**k:(torch.zeros(4,4),torch.zeros(4,4)),'sigmoid_mul_fp8_row':lambda *a:(None,None),'fp8a_decode_gemm_part':lambda *a:(None,1),'splitk_add_rms_norm_fp8':lambda *a,**kw:(_ for _ in ()).throw(AssertionError('MLP input was quantized FP8')),'splitk_add_gemma_rms_norm_bf16':lambda p,s,x,n,k,**kw:x.clone()})
        out=ns['decode_trunk_forward'](torch.zeros(1,4,16,dtype=torch.bfloat16),fw,fex,None,None)
        assert len(calls)==6 and torch.equal(out,torch.full_like(out,.5))
        print('CPU fused decode: FP8 attention preserved, BF16 NVFP4 MLP boundary, residual flow PASS')

    def test_v3_hadamard_and_mixed_fp8_mlp_loader_and_execution(self):
        import ast, gc, json, sys, tempfile
        from pathlib import Path
        from types import SimpleNamespace
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root))
        from sash.kernels.nvfp4 import quantize_nvfp4
        from sash.quant_checkpoint import NVFP4_FORMAT_V3
        source = (root / 'sash/engine.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        names = {'W', '_Checkpoint', 'load_weights', '_nvfp4_mlp'}
        subset = ast.Module(body=[n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names], type_ignores=[])
        weights = {}
        def bf(key, shape):
            weights[key] = torch.arange(torch.tensor(shape).prod().item(), dtype=torch.float32).reshape(shape).to(torch.bfloat16) / 100
        def fp(prefix, n=16, k=16, row=True):
            weights[prefix+'.qweight'] = torch.linspace(-2, 2, n*k).reshape(n,k).to(torch.float8_e4m3fn).view(torch.uint8)
            weights[prefix+'.scale'] = torch.linspace(.01,.03,n) if row else torch.tensor([0.125],dtype=torch.float32)
        for key in ['model.language_model.norm.weight', 'mtp.pre_fc_norm_hidden.weight', 'mtp.pre_fc_norm_embedding.weight', 'mtp.layers.0.input_layernorm.weight', 'mtp.layers.0.post_attention_layernorm.weight', 'mtp.norm.weight']:
            bf(key,(16,))
        fp('model.language_model.embed_tokens',32,row=True)
        fp('lm_head',32,row=True)
        fp8_down = 'model.language_model.layers.0.mlp.down_proj'
        for i in range(2):
            lp=f'model.language_model.layers.{i}.'
            bf(lp+'input_layernorm.weight',(16,)); bf(lp+'post_attention_layernorm.weight',(16,))
            for proj in ['gate_proj','up_proj','down_proj']:
                n,k=(16,32) if proj=='down_proj' else (32,16)
                base=lp+'mlp.'+proj
                if base == fp8_down:
                    fp(base,n,k,row=True)
                else:
                    q=quantize_nvfp4(torch.linspace(-1,1,n*k).reshape(n,k))
                    weights[base+'.qweight']=q.packed
                    weights[base+'.weight_scale']=q.block_scale
                    weights[base+'.weight_scale_2']=q.global_scale
            if i==0:
                for proj,n,k in [('q_proj',32,16),('k_proj',8,16),('v_proj',8,16),('o_proj',16,16)]: fp(lp+'self_attn.'+proj,n,k,row=True)
                bf(lp+'self_attn.q_norm.weight',(8,)); bf(lp+'self_attn.k_norm.weight',(8,))
            else:
                dp=lp+'linear_attn.'
                bf(dp+'conv1d.weight',(32,1,4)); bf(dp+'A_log',(2,)); bf(dp+'dt_bias',(2,)); bf(dp+'norm.weight',(8,))
                for proj,n,k in [('in_proj_qkv',32,16),('in_proj_z',16,16),('in_proj_b',2,16),('in_proj_a',2,16),('out_proj',16,16)]: fp(dp+proj,n,k,row=True)
        fp('mtp.fc',16,32,row=True)
        for proj,n,k in [('q_proj',32,16),('k_proj',8,16),('v_proj',8,16),('o_proj',16,16)]: fp('mtp.layers.0.self_attn.'+proj,n,k,row=True)
        bf('mtp.layers.0.self_attn.q_norm.weight',(8,)); bf('mtp.layers.0.self_attn.k_norm.weight',(8,))
        for proj in ['gate_proj','up_proj','down_proj']: fp('mtp.layers.0.mlp.'+proj,32 if proj!='down_proj' else 16,16 if proj!='down_proj' else 32,row=True)
        meta={'format':NVFP4_FORMAT_V3,'mlp_quant':{'data':'fp4_e2m1_packed_low_nibble_first','group_size':16,'block_scale':'fp8_e4m3fn_as_uint8_linear_N_by_K_over_16_not_cutlass_swizzled','global_scale':'float32','hadamard_block':16,'fp8_projections':[fp8_down],'layers':2,'projections':['gate_proj','up_proj','down_proj']},'sensitive_linear_quant':{'data':'fp8_e4m3fn_as_uint8','scale':'float32_per_row'},'embedding_quant':{'data':'fp8_e4m3fn_as_uint8','scale':'float32_per_row'}}
        cfg={'text_config':{'hidden_size':16,'intermediate_size':32,'num_hidden_layers':2,'vocab_size':32,
                            'num_attention_heads':2,'num_key_value_heads':1,'head_dim':8,
                            'layer_types':['full_attention','linear_attention'],
                            'linear_key_head_dim':8,'linear_value_head_dim':8,
                            'linear_num_key_heads':1,'linear_num_value_heads':2,'linear_conv_kernel_dim':4}}
        def fp8_gemm_cpu(x, w_fp8, sc):
            return (x.float() @ (w_fp8.float() * sc.t()).t()).bfloat16()
        ns={'torch':torch,'Path':Path,'gc':gc,'safe_open':safe_open,'F':torch.nn.functional,'TP_SIZE':1,'TP_RANK':0,'DEVICE':'cpu','DTYPE':torch.bfloat16,'USE_AMPERE_QUANT':False,'N_LAYERS':2,'ATTN_LAYERS':{0},'DN_KEY_HEADS':1,'DN_VAL_HEADS':2,'DN_DIM':8,'VOCAB':32,'config':SimpleNamespace(get_bool=lambda k:k=='NVFP4_DECODE_W4A16',get_str=lambda k:'reference'),'_ARCH_PROFILE':SimpleNamespace(supports_nvfp4=False),'PinnedFP8Embedding':object,'_load_draft_head':lambda *a,**kw:None,'shard_gdn_qkv':lambda x,*a:x,'fp8_quant_w_tensor':None,'fp8_quant_w':None,'fused_silu_mul_bf16':lambda g,u:(torch.nn.functional.silu(g.float())*u.float()).bfloat16(),'fp8w_bf16a_gemm':fp8_gemm_cpu,'fp8_quant_act':lambda x:(x,None),'_fp8_linear_or_raw':lambda x,sa,w,s:fp8_gemm_cpu(x,w,s)}
        exec(compile(subset,'engine_subset_v3','exec'),ns)
        with tempfile.TemporaryDirectory(prefix='lumine2-engine-v3-') as directory:
            root_d=Path(directory)
            (root_d/'config.json').write_text(json.dumps(cfg),encoding='utf-8')
            (root_d/'lumine2_nvfp4_quant_config.json').write_text(json.dumps(meta),encoding='utf-8')
            save_file(weights,str(root_d/'model.safetensors'))
            w=ns['load_weights'](root_d)
            assert w.nvfp4_hadamard == 16
            assert w.layers[0].gate_nvfp4.hadamard_block == 16
            assert w.layers[0].down_nvfp4 is None and w.layers[0].down_fp8.shape == (16, 32)
            assert w.layers[1].down_nvfp4.hadamard_block == 16
            x=torch.randn(1,4,16,dtype=torch.bfloat16)
            y0=ns['_nvfp4_mlp'](x,w.layers[0],'decode_w4a16')
            y1=ns['_nvfp4_mlp'](x,w.layers[1],'decode_w4a16')
            assert y0.shape == (1,4,16) and y1.shape == (1,4,16)
            assert torch.isfinite(y0).all() and torch.isfinite(y1).all()


if __name__ == "__main__":
    unittest.main()
