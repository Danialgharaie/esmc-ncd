from init import *
import data_structure.Term as fd
from notebooks.display.axis_sizes import AxisSizes,present
from pathlib import Path
import re
prefix=Path('template').read_text().split('id="tsncd-embedded-message">')[0]+'id="tsncd-embedded-message">'
prefix=prefix.replace("=== 'light' || theme === 'dark' ? theme : 'light'","=== 'light' || theme === 'dark' ? theme : 'dark'")
prefix=re.sub('<title>.*?</title>','<title>FIGTITLE · ESM C 6B</title>',prefix)
suffix='</script><script src="ncd-embed.js"></script><script src="tsncd.f271d5573f11.js"></script></body></html>'
sizes=dict(m=2560,f=6912,h=40,d=64,r=32,v=64,c=16384,k=64,P=2)
codes=dict(x='tokens',y='key_positions',m='hidden_size',f='intermediate_size',h='num_attention_heads',d='head_dim',r='rotary_pairs',v='vocab_size',c='codebook_dim',k='k',n='valid_tokens',P='pair_components')
def axis(s):return cat.RawAxis.named(s,code_form=codes[s])
x,y,m,f,h,d,r,v,c,k,n,P=map(axis,'xymfhdrvcknP')
base='https://github.com/Biohub/esm/blob/0e49787c701f63416d39b0007a2ee4269e740620/esm/models/esmc/'
def group(t,title,desc='',eq='',ref='',link='',repeat=1,hidden=False):
 refs=[]
 if link:refs.append(cat.CodeReference(label='Open diagram',url=link+'.html'))
 if ref:
  file,lo,hi=ref.split()
  refs.append(cat.CodeReference(label=file+'.py · '+lo+'–'+hi,url=base+file+'.py#L'+lo+'-L'+hi))
 return cat.Block.template(t,title=r'\text{'+title+'}',description=desc,formula=eq or None,references=tuple(refs),repetition=repeat,fill_color='#FAF4CC' if link else '#F3DBE7',drawing=cat.BlockDrawing.BODY_IN_PLACE if hidden else None)
def box(t,label,*args):return ops.BlockOperator.template(group(t,*args),label)
def op(label,a,b=None):return ops.sized(ops.GenericOperator(fd.DynamicName(label)),a,a if b==None else b)
def ln(bias=True,ref=None):
 label=r'\mathrm{LN}_{\gamma,\beta}' if bias else r'\mathrm{LN}_{\gamma}'
 return box(op(label,(m,)),label,'Layer normalization','Normalize across all 2,560 channels with the population variance. '+('Learned scale and offset.' if bias else 'Learned scale only.'),r'\gamma\odot(z-\mu)/\sqrt{\sigma^2+10^{-5}}'+(r'+\beta' if bias else ''),ref or ('layers 315 342' if bias else 'layers 408 423'))
def lin(a,b,name,bias=False):return ops.Linear.template((a,),(b,),name,bias=bias)
def act(label):return ops.Elementwise.template(name=label)
def save(key,title,t):
 model=present(to_morphism(group(t,title),recycle=True),AxisSizes.SUBSCRIPT,sizes)
 aux=auxiliary_information(model,assigned_sizes=sizes)
 for row in aux['legend']:
  row['codeName']=codes.get(row['text'],row['codeName'])
 msg=dict(msgType='dataUpdate',data=tj.TermJSONConverter.export_to_json(model),settings=dict(darkMode=True,debugBorders=False,width=6000,subBlocks=False,drawnBlockTags=[],legend=True,inspectionBoxes=True,axisHover='legend',axisLabelFontSize=0.8,title=title,heading='none',displayMode='fast'),auxiliary=aux)
 Path('out/'+key+'.html').write_text(prefix.replace('FIGTITLE',title)+json.dumps(msg).replace('</','<\\/')+suffix)
 print(key,[(i['text'],i['size']) for i in aux['legend']])
F='layers 263 301'
gate=group(lin(m,f,'W_g') @ act(r'\mathrm{SiLU}'),'Gate','The packed first projection stores gate rows first.',r'g=\mathrm{SiLU}(W_g z)',F)
up=lin(m,f,'W_u')
ffn=ln(True,F) @ (0,0) @ (gate*up) @ ops.Einops.template('f, f -> f') @ lin(f,m,'W_d')
save('swiglu','SwiGLU feed-forward network',x >> group(ffn,'Gated projection','The gate and up matrices are the two halves of one bias-free projection. Only the gate passes through SiLU.',r'W_d(\mathrm{SiLU}(W_g z)\odot W_u z)',F))
def ident(*dims):return cat.ProdObject((cat.Array(cat.Reals(),dims),)).identity()
def generic(label,sig):return ops.GenericOperator.template(label,sig)
A='layers 435 473'
R='layers 93 190'
B='layers 598 608'
T='layers 703 720'
L='model 542 553'
S='sae 139 170'
M='model 330 377'
def wide(label,inputs,outputs):
 return cat.Broadcasted(operator=ops.GenericOperator(fd.DynamicName(label)),input_weaves=tuple(cat.Weave(cat.Reals(),a) for a in inputs),output_weaves=tuple(cat.Weave(cat.Reals(),a) for a in outputs),reindexings=tuple(cat.ProdObject().identity() for a in inputs))
def tile(name,ins,outs,title,desc,eq,ref):
 return box(wide(name,ins,outs),name,title,desc,eq,ref)
def rot():
 split=tile(r'\mathrm{split}',[(x,h,d)],[(x,h,r),(x,h,r)],'Two halves','Each head splits at channel 32.','a=z_{0:32},\\quad b=z_{32:64}',R)
 mix=tile(r'R_p',[(x,h,r),(x,h,r)],[(x,h,r),(x,h,r)],'Rotate','Pair the same channel from the two halves.',r'(a,b)\mapsto(a\cos\theta-b\sin\theta,b\cos\theta+a\sin\theta)',R)
 join=tile(r'\mathrm{join}',[(x,h,r),(x,h,r)],[(x,h,d)],'Reassemble','Concatenate the two rotated halves.',r'[a^\prime,b^\prime]',R)
 return split @ mix @ join
rotation=group(rot(),'Rotation of paired coordinates','Within a head, the two halves are paired at offsets 0 and 32. Position p sets the angle for each pair. Values bypass this operation.',r'\theta_{pj}=p\,10000^{-2j/64},\quad (a,b)\mapsto(a\cos\theta-b\sin\theta,b\cos\theta+a\sin\theta)',R)
save('rope','Rotary position embedding',rotation)
dot=ops.Einops.template('x h d, y h d -> h x y')
score=group(dot @ act(r'\div 8') @ act(r'+M') @ ops.SoftMax.template(),'Attention probabilities','The additive mask excludes padded keys or disallowed sequence IDs. Attention is bidirectional. Each row is normalized over key positions.',r'P_{hij}=\mathrm{softmax}_j(Q_{hi}K_{hj}^{T}/8+M_{ij})',A)
core=score @ ops.Einops.template('h x y, y h d -> x h d')
save('head','Scaled dot-product attention',core)
def branch(j):
 a=lin(m,m,'W_'+j)
 if j!='V':a=a @ ln(False)
 a=x >> (a @ op(r'\mathrm{view}',(m,),(h,d)))
 if j!='V':a=a @ box(op(r'R',(x,h,d)),'R_p','Rotary position embedding','Each head rotates pairs of coordinates across the two halves of its vector.',r'R_p',R,'rope')
 return group(a,dict(Q='Query',K='Key',V='Value')[j],'A separate slice of the packed QKV projection.'+(' Full-width LayerNorm precedes the head split.' if j!='V' else ' Values bypass LayerNorm and rotation.'),'',A)
qkv=(x >> ln()) @ (0,0,0) @ (branch('Q')*branch('K')*branch('V'))
att=qkv @ box(generic('A','x h d, x h d, x h d -> x h d'),'A','Scaled dot-product attention','The forty heads mix positions independently.',r'\mathrm{softmax}(QK^T/8+M)V',A,'head') @ (x >> (op(r'\mathrm{merge}',(h,d),(m,)) @ lin(m,m,'W_O')))
save('attention','Multi-head self-attention',att)
def attention_box():return box(op('A',(x,m)),'Attn','Self-attention','Pre-normalization, QKV projection, query and key normalization, RoPE, attention and output projection.',r'W_O\,\mathrm{concat}_h(P_h V_h)',A,'attention')
def mlp_box():return x >> box(op('F',(m,)),'MLP','SwiGLU','The second branch sees the updated residual.',r'W_d(\mathrm{SiLU}(W_g z)\odot W_u z)',F,'swiglu')
def residual(t,name):
 return group((0,0) @ (t @ act(r'\div s')) @ ops.AdditionOp.template(),name,'This branch divides the update by the depth scale before adding the unchanged input.',r's=\sqrt{80/36},\quad X\mapsto X+F(X)/s',B)
block=residual(attention_box(),'Attention update') @ residual(mlp_box(),'Feed-forward update')
save('block','Transformer block',block)
lm=group(lin(m,m,'W_1',True) @ act(r'\mathrm{GELU}') @ ln(True,L) @ lin(m,v,'W_2',True),'Token scores','Both affine maps have biases. The last projection is untied from the input table. The model returns logits before any softmax.',r'W_2\,\mathrm{LN}(\mathrm{GELU}(W_1 H_{80}+b_1))+b_2',L)
save('logits','Masked language head',x >> lm)
embed=ops.Embedding.template('v',(m,),'I')
rseq=cat.RawAxis.named('l',code_form='raw_length')
tokens=group(op(r'\mathrm{tokenize}',(rseq,),(x,)),'Sequence tokens','Character-level vocabulary with 33 named tokens. CLS and EOS wrap the sequence. Padding has ID 1. The default valid-token mask excludes padding.',r'\mathrm{AGL}\mapsto(0,5,6,4,2)','tokenizer 10 120')
save('embedding','Token embedding and mask',tokens @ (0,0) @ ((x >> embed)*(x >> act(r'\ne 1'))))
def stack(count):
 return group(box(op('B',(x,m)),'B','Transformer block','Distinct parameters in each block. Attention updates the residual before the feed-forward branch.',r'X_l=B_l(X_{l-1})',B,'block'),'Transformer stack','The loop count denotes separate blocks with the same structure.',r'X_l=B_l(X_{l-1})',T,'',count)
def sae_box():return box(op('SAE',(n,m),(n,c)),'SAE','Layer 60 sparse autoencoder','The example uses 16,384 features and k = 64. The feature readout does not modify the transformer.',r'a=\mathrm{TopK}_{64}(\mathrm{ReLU}((z-b_{dec})W_{enc}))',S,'sae')
select=box(op('select',(x,m),(n,m)),r'\mathrm{valid}','Select valid tokens','The batch axis is implicit. Boolean indexing flattens valid positions across the batch, retaining CLS and EOS. The attached SAE path rejects mask tokens.',r'X=H_{60}[\mathrm{valid}]',M,'sae-input')
lm_box=x >> box(op('LM',(m,),(v,)),'LM','Language head','Per-token logits from the normalized final state.',r'\mathrm{LM}(H_{80})',L,'logits')
embedding=x >> box(op('E',(),(m,)),'E','Embedding','Learned lookup into 64 rows. Input token IDs include boundary tokens.',r'H_0=E[I]','model 257 269','embedding')
final=group(x >> ln(False,'layers 662 668'),'Final norm','Scale only. The raw state is available separately. The last collected state is normalized.',r'H_{80}=\mathrm{LN}_{\gamma}(X_{80})',T)
trunk=stack(20) @ final @ (0,0) @ (lm_box*ident(x,m))
tap=group(select @ sae_box(),'Layer 60 readout','The example reads the state after block 60. This branch is optional.',r'a=\mathrm{SAE}(H_{60}[\mathrm{valid}])',M)
save('encoder','ESM C 6B with a layer 60 SAE',embedding @ stack(60) @ (0,0) @ (trunk*tap))
update=group(tile(r'\Delta',[(x,m),(x,m)],[(x,m)],'Subtract','Take the difference of adjacent collected states.',r'H_l-H_{l-1}',M),'Residual update','The mlp release takes an adjacent-state difference in native esm. Layer zero uses the embedding directly. At layer 80 the upper state includes final normalization.',r'\Delta_l=H_l-H_{l-1}',M)
valid=op(r'\mathrm{valid}',(x,m),(n,m))
save('sae-input','Two SAE input conventions',(0,0,1) @ (group(valid,'State SAE','Uses the selected state directly. Valid special tokens remain.',r'H_l[\mathrm{valid}]',M)*(update @ valid)))
standard=group(op(r'\mathrm{zscore}',(m,)),'Standardize','Subtract each token’s channel mean, then divide by the sample standard deviation plus epsilon. The correction is one.',r'z=(X-\mu)/(\mathrm{std}(X-\mu)+10^{-5})',S)
encode=group(op(r'-b_{\rm dec}',(m,)) @ lin(m,c,'W_e') @ act(r'\mathrm{ReLU}'),'Encode','Center by the decoder bias. No separate encoder bias is present.',r'p=\max(0,(z-b_{\rm dec})W_{\rm enc})',S)
sparse=group(tile(r'\mathrm{TopK}',[(c,)],[(k,),(k,)],'Top 64','Return values and indices for each token.',r'v,I=\mathrm{topk}(p,64)',S) @ tile(r'\mathrm{scatter}',[(k,),(k,)],[(c,)],'Scatter','Write the selected values into a zero vector.',r'a_{I_j}=v_j',S),'Sparse selection','TopK returns values and indices. Scatter places them in an otherwise zero vector. Up to 64 entries can be nonzero.',r'a=\mathrm{scatter}(0,I_k,p_{I_k})',S)
decode=group(lin(c,m,'W_d') @ op(r'+b_{\rm dec}',(m,)),'Decode','The decoder has separate weights. The target is the standardized input.',r'\hat z=aW_{\rm dec}+b_{\rm dec}',S)
loss=group(tile(r'\mathrm{MSE}',[(n,m),(n,m)],[(n,)],'Mean squared error','Average over channels only.',r'\|\hat z-z\|^2/2560',S),'Error','One mean squared error for each valid token. The registered readout discards this auxiliary loss.',r'\ell=\|\hat z-z\|^2/2560',S)
readout=box(op('a',(c,)),'a','Feature readout','The wrapper detaches the code and converts the result to sparse COO. Optional scaling happens on this branch only.',r'a\mapsto\mathrm{sparse}(a)',M,'sae-output')
sae=(n >> standard) @ (0,0) @ (n >> (encode @ sparse @ (0,0) @ (readout*decode))) @ (ident(n,c)*loss)
save('sae','Layer 60 sparse autoencoder',sae)
save('sae-output','Registered SAE readout',group(op(r'\mathrm{detach}',(n,c)) @ group(op(r'\div\mathrm{max}',(n,c)) @ op(r'\times\mathrm{idf}',(n,c)),'Optional scaling','Enabled only with normalize_sae=True. Both buffers default to ones when absent.',r'a_{ij}\mapsto a_{ij}\,\mathrm{idf}_j/\mathrm{max}_j',M) @ op(r'\mathrm{COO}',(n,c)),'Feature magnitudes','With default settings the detach result goes straight to sparse COO. The output key is layer followed by the layer number.',r'a\in\mathbb R^{N\times C}',M))
fullblock=residual(att,'Self-attention') @ residual(x >> ffn,'SwiGLU')
save('expanded','One complete transformer block',fullblock)
fulltop=stack(20) @ final @ (0,0) @ ((x >> lm)*ident(x,m))
fullbottom=group(select @ (sae),'Layer 60 sparse autoencoder','This readout is optional. The upper output is the feature code. The lower output is the standalone reconstruction loss.',r'a,\\ell=\\mathrm{SAE}(H_{60})',S,'sae')
save('complete','ESM C 6B and sparse autoencoder',embedding @ stack(59) @ group(fullblock,'Block 60','All 80 blocks share this architecture and have distinct parameters.',r'X_{60}=B_{60}(X_{59})',B,'expanded') @ (0,0) @ (fulltop*fullbottom))
