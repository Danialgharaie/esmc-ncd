"""Generate the ESM C and SAE circuits with pyncd. Run from the checkout root."""

import html
import json
import re
import shutil
import sys
from pathlib import Path

from tree import names, tree

sys.path.insert(0, str(Path(".pyncd").resolve()))
import data_structure.Category as cat
import data_structure.Operators as ops
import data_structure.Term as fd
import data_transfer.term_json as tj
from notebooks.display.axis_sizes import AxisSizes, present
from websocket_transfer.auxiliary_information import auxiliary_information
from websocket_transfer.send_morphism import to_morphism

out = Path("out")
out.mkdir(exist_ok=True)
for file in Path("vendor").glob("*.js"):
    shutil.copyfile(file, out / file.name)
shapes = []
prefix = (
    Path("vendor/template.html").read_text().split('id="tsncd-embedded-message">')[0]
    + 'id="tsncd-embedded-message">'
)
prefix = prefix.replace(
    "=== 'light' || theme === 'dark' ? theme : 'light'",
    "=== 'light' || theme === 'dark' ? theme : 'dark'",
)
prefix = re.sub("<title>.*?</title>", "<title>FIGTITLE · ESM C 6B</title>", prefix)
suffix = '</script><script src="ncd-embed.js"></script><script src="tsncd.f271d5573f11.js"></script></body></html>'
sizes = dict(m=2560, f=6912, h=40, d=64, r=32, v=64, c=16384, k=64, P=2)
codes = dict(
    x="tokens",
    y="key_positions",
    m="hidden_size",
    f="intermediate_size",
    h="num_attention_heads",
    d="head_dim",
    r="rotary_pairs",
    v="vocab_size",
    c="codebook_dim",
    k="k",
    n="valid_tokens",
    P="pair_components",
)


def axis(s):
    return cat.RawAxis.named(s, code_form=codes[s])


x, y, m, f, h, d, r, v, c, k, n, P = map(axis, "xymfhdrvcknP")
base = "https://github.com/Biohub/esm/blob/0e49787c701f63416d39b0007a2ee4269e740620/esm/models/esmc/"


def group(t, title, desc="", eq="", ref="", link="", repeat=1, hidden=False):
    refs = []
    if link:
        refs.append(cat.CodeReference(label="Open diagram", url=link + ".html"))
    if ref:
        file, lo, hi = ref.split()
        refs.append(
            cat.CodeReference(
                label=file + ".py · " + lo + "–" + hi,
                url=base + file + ".py#L" + lo + "-L" + hi,
            )
        )
    return cat.Block.template(
        t,
        title=r"\text{" + title + "}",
        description=desc,
        formula=eq or None,
        references=tuple(refs),
        repetition=repeat,
        fill_color="#FAF4CC" if link else "#F3DBE7",
        drawing=cat.BlockDrawing.BODY_IN_PLACE if hidden else None,
    )


def box(t, label, *args):
    return ops.BlockOperator.template(group(t, *args), label)


def op(label, a, b=None):
    return ops.sized(
        ops.GenericOperator(fd.DynamicName(label)), a, a if b is None else b
    )


def ln(bias=True, ref=None):
    label = r"\mathrm{LN}_{\gamma,\beta}" if bias else r"\mathrm{LN}_{\gamma}"
    return box(
        op(label, (m,)),
        label,
        "Layer normalization",
        "Normalize across all 2,560 channels with the population variance. "
        + ("Learned scale and offset." if bias else "Learned scale only."),
        r"\gamma\odot(z-\mu)/\sqrt{\sigma^2+10^{-5}}" + (r"+\beta" if bias else ""),
        ref or ("layers 315 342" if bias else "layers 408 423"),
        "norm" if bias else "scale-norm",
    )


def lin(a, b, name, bias=False):
    return ops.Linear.template((a,), (b,), name, bias=bias)


def act(label):
    return ops.Elementwise.template(name=label)


registry = {}


def save(key, title, t):
    """Render one pyncd expression and record its external tensor signature."""
    if key in registry:
        raise ValueError(f"Duplicate diagram key: {key}")
    registry[key] = title
    model = present(
        to_morphism(group(t, title), recycle=True), AxisSizes.SUBSCRIPT, sizes
    )
    aux = auxiliary_information(model, assigned_sizes=sizes)
    for row in aux["legend"]:
        row["codeName"] = codes.get(row["text"], row["codeName"])
    msg = dict(
        msgType="dataUpdate",
        data=tj.TermJSONConverter.export_to_json(model),
        settings=dict(
            darkMode=True,
            debugBorders=False,
            width=6000,
            subBlocks=False,
            drawnBlockTags=[],
            legend=True,
            inspectionBoxes=True,
            axisHover="legend",
            axisLabelFontSize=0.8,
            title=title,
            heading="none",
            displayMode="fast",
        ),
        auxiliary=aux,
    )
    Path("out/" + key + ".html").write_text(
        prefix.replace("FIGTITLE", title)
        + json.dumps(msg).replace("</", "<\\/")
        + suffix
    )

    def describe(arrays):
        return ",".join(
            "".join(
                u.uid._name.to_bodies() if u.uid._name else "?" for u in arr.shape()
            )
            for arr in arrays
        )

    shapes.append(f"{key} {describe(model.dom())} -> {describe(model.cod())}")


# The gate and up branches are slices of one packed MLP projection.
F = "layers 263 301"
gate = group(
    lin(m, f, "W_g")
    @ box(
        op(r"\mathrm{SiLU}", (f,)),
        r"\mathrm{SiLU}",
        "Gate activation",
        "Multiply the gate by its own sigmoid.",
        r"g\sigma(g)",
        F,
        "silu",
    ),
    "Gate",
    "The packed first projection stores gate rows first.",
    r"g=\mathrm{SiLU}(W_g z)",
    F,
)
up = box(
    lin(m, f, "W_u"),
    "W_u",
    "Packed gate and value",
    "Two views of the same linear map.",
    r"[g,u]=W_1 z",
    F,
    "up",
)
ffn = (
    ln(True, F)
    @ (0, 0)
    @ (gate * up)
    @ ops.Einops.template("f, f -> f")
    @ lin(f, m, "W_d")
)
save(
    "swiglu",
    "SwiGLU feed-forward network",
    x
    >> group(
        ffn,
        "Gated projection",
        "The gate and up matrices are the two halves of one bias-free projection. Only the gate passes through SiLU.",
        r"W_d(\mathrm{SiLU}(W_g z)\odot W_u z)",
        F,
    ),
)


def ident(*dims):
    return cat.ProdObject((cat.Array(cat.Reals(), dims),)).identity()


def generic(label, sig):
    return ops.GenericOperator.template(label, sig)


# Source spans for the inspection boxes, relative to the pinned Biohub revision.
A = "layers 435 473"
R = "layers 93 190"
B = "layers 598 608"
T = "layers 703 720"
L = "model 542 553"
S = "sae 139 170"
M = "model 330 377"


def wide(label, inputs, outputs):
    return cat.Broadcasted(
        operator=ops.GenericOperator(fd.DynamicName(label)),
        input_weaves=tuple(cat.Weave(cat.Reals(), a) for a in inputs),
        output_weaves=tuple(cat.Weave(cat.Reals(), a) for a in outputs),
        reindexings=tuple(cat.ProdObject().identity() for a in inputs),
    )


def tile(name, ins, outs, title, desc, eq, ref):
    return box(
        wide(name, ins, outs),
        name,
        title,
        desc,
        eq,
        ref,
        {
            "Top 64": "topk",
            "Scatter": "topk",
            "Mean squared error": "error",
            "Rotate": "pair",
            "Subtract": "delta",
        }.get(title, ""),
    )


def rot():
    split = tile(
        r"\mathrm{split}",
        [(x, h, d)],
        [(x, h, r), (x, h, r)],
        "Two halves",
        "Each head splits at channel 32.",
        "a=z_{0:32},\\quad b=z_{32:64}",
        R,
    )
    mix = tile(
        r"R_p",
        [(x, h, r), (x, h, r)],
        [(x, h, r), (x, h, r)],
        "Rotate",
        "Pair the same channel from the two halves.",
        r"(a,b)\mapsto(a\cos\theta-b\sin\theta,b\cos\theta+a\sin\theta)",
        R,
    )
    join = tile(
        r"\mathrm{join}",
        [(x, h, r), (x, h, r)],
        [(x, h, d)],
        "Reassemble",
        "Concatenate the two rotated halves.",
        r"[a^\prime,b^\prime]",
        R,
    )
    return split @ mix @ join


rotation = group(
    rot(),
    "Rotation of paired coordinates",
    "Within a head, the two halves are paired at offsets 0 and 32. Position p sets the angle for each pair. Values bypass this operation.",
    r"\theta_{pj}=p\,10000^{-2j/64},\quad (a,b)\mapsto(a\cos\theta-b\sin\theta,b\cos\theta+a\sin\theta)",
    R,
)
save("rope", "Rotary position embedding", rotation)
dot = ops.Einops.template("x h d, y h d -> h x y")
score = group(
    dot
    @ act(r"\div 8")
    @ box(
        op("M", (y,)),
        r"+M",
        "Apply mask",
        "Blocked scores become negative infinity.",
        r"M_{ij}\in\{0,-\infty\}",
        A,
        "mask",
    )
    @ box(
        op("P", (y,)),
        r"\mathrm{softmax}",
        "Attention distribution",
        "Each row is normalized over allowed key positions.",
        r"P_j=\exp(s_j)/\sum_k\exp(s_k)",
        A,
        "softmax",
    ),
    "Attention probabilities",
    "The additive mask excludes padded keys or disallowed sequence IDs. Attention is bidirectional. Each row is normalized over key positions.",
    r"P_{hij}=\mathrm{softmax}_j(Q_{hi}K_{hj}^{T}/8+M_{ij})",
    A,
)
core = score @ ops.Einops.template("h x y, y h d -> x h d")
save(
    "head",
    "Scaled dot-product attention",
    score
    @ box(
        ops.Einops.template("h x y, y h d -> x h d"),
        "PV",
        "Value aggregation",
        "Sum values over key positions independently per query and head.",
        r"Y_{ihd}=\sum_j P_{hij}V_{jhd}",
        A,
        "values",
    ),
)


def branch(j):
    a = box(
        lin(m, m, "W_" + j),
        "W_" + j,
        "Packed projection",
        "Three slices of the same packed matrix act on the normalized state.",
        r"[Q,K,V]=zW_{QKV}^T",
        A,
        "qkv",
    )
    if j != "V":
        a = a @ ln(False)
    a = x >> (a @ op(r"\mathrm{view}", (m,), (h, d)))
    if j != "V":
        a = a @ box(
            op(r"R", (x, h, d)),
            "R_p",
            "Rotary position embedding",
            "Each head rotates pairs of coordinates across the two halves of its vector.",
            r"R_p",
            R,
            "rope",
        )
    return group(
        a,
        dict(Q="Query", K="Key", V="Value")[j],
        "A separate slice of the packed QKV projection."
        + (
            " Full-width LayerNorm precedes the head split."
            if j != "V"
            else " Values bypass LayerNorm and rotation."
        ),
        "",
        A,
    )


# Parallel Q, K and V paths share the normalized input.
qkv = (x >> ln()) @ (0, 0, 0) @ (branch("Q") * branch("K") * branch("V"))
att = (
    qkv
    @ box(
        generic("A", "x h d, x h d, x h d -> x h d"),
        "A",
        "Scaled dot-product attention",
        "The forty heads mix positions independently.",
        r"\mathrm{softmax}(QK^T/8+M)V",
        A,
        "head",
    )
    @ (
        x
        >> (
            op(r"\mathrm{merge}", (h, d), (m,))
            @ box(
                lin(m, m, "W_O"),
                "W_O",
                "Output projection",
                "Mix channels from all heads after concatenation.",
                r"Y=W_O [Y_1;\dots;Y_{40}]",
                A,
                "merge",
            )
        )
    )
)
save("attention", "Multi-head self-attention", att)


def attention_box():
    return box(
        op("A", (x, m)),
        "Attn",
        "Self-attention",
        "Pre-normalization, QKV projection, query and key normalization, RoPE, attention and output projection.",
        r"W_O\,\mathrm{concat}_h(P_h V_h)",
        A,
        "attention",
    )


def mlp_box():
    return x >> box(
        op("F", (m,)),
        "MLP",
        "SwiGLU",
        "The second branch sees the updated residual.",
        r"W_d(\mathrm{SiLU}(W_g z)\odot W_u z)",
        F,
        "swiglu",
    )


def residual(t, name):
    return group(
        (0, 0)
        @ (
            t
            @ box(
                op("s", (x, m)),
                r"\div s",
                "Residual scale",
                "Only the branch output is divided by the depth scale.",
                r"s=\sqrt{80/36}",
                "layers 650 663",
                "residual",
            )
        )
        @ ops.AdditionOp.template(),
        name,
        "This branch divides the update by the depth scale before adding the unchanged input.",
        r"s=\sqrt{80/36},\quad X\mapsto X+F(X)/s",
        B,
    )


block = residual(attention_box(), "Attention update") @ residual(
    mlp_box(), "Feed-forward update"
)
save("block", "Transformer block", block)
lm = group(
    lin(m, m, "W_1", True)
    @ box(
        op("G", (m,)),
        r"\mathrm{GELU}",
        "Gaussian error linear unit",
        "Each coordinate is multiplied by the Gaussian CDF.",
        r"t\Phi(t)",
        L,
        "gelu",
    )
    @ ln(True, L)
    @ box(
        lin(m, v, "W_2", True),
        "W_2",
        "Vocabulary projection",
        "One affine score per output slot.",
        r"zW_2^T+b_2",
        L,
        "vocab",
    ),
    "Token scores",
    "Both affine maps have biases. The last projection is untied from the input table. The model returns logits before any softmax.",
    r"W_2\,\mathrm{LN}(\mathrm{GELU}(W_1 H_{80}+b_1))+b_2",
    L,
)
save("logits", "Masked language head", x >> lm)
embed = ops.Embedding.template("v", (m,), "I")
rseq = cat.RawAxis.named("l", code_form="raw_length")
tokens = box(
    op(r"\mathrm{tokenize}", (rseq,), (x,)),
    r"\mathrm{tokens}",
    "Sequence tokens",
    "Character-level vocabulary with 33 named tokens. CLS and EOS wrap the sequence. Padding has ID 1. The default valid-token mask excludes padding.",
    r"\mathrm{AGL}\mapsto(0,5,6,4,2)",
    "tokenizer 10 120",
    "tokens",
)
save(
    "embedding",
    "Token embedding and mask",
    tokens
    @ (0, 0)
    @ (
        (x >> embed)
        * (
            box(
                op("mask", (x,)),
                r"\ne 1",
                "Padding mask",
                "The default valid-token mask is shared by attention and state selection.",
                r"V_i=[I_i\ne1]",
                "model 435 487",
                "mask",
            )
        )
    ),
)


def stack(count):
    return group(
        box(
            op("B", (x, m)),
            "B",
            "Block in stack",
            "Distinct parameters in each block. Attention updates the residual before the feed-forward branch.",
            r"X_l=B_l(X_{l-1})",
            B,
            "stack",
        ),
        "Transformer stack",
        "The loop count denotes separate blocks with the same structure.",
        r"X_l=B_l(X_{l-1})",
        T,
        "",
        count,
    )


def sae_box():
    return box(
        op("SAE", (n, m), (n, c)),
        "SAE",
        "Layer 60 sparse autoencoder",
        "The example uses 16,384 features and k = 64. The feature readout does not modify the transformer.",
        r"a=\mathrm{TopK}_{64}(\mathrm{ReLU}((z-b_{dec})W_{enc}))",
        S,
        "sae",
    )


select = box(
    op("select", (x, m), (n, m)),
    r"\mathrm{valid}",
    "Select valid tokens",
    "The batch axis is implicit. Boolean indexing flattens valid positions across the batch, retaining CLS and EOS. The attached SAE path rejects mask tokens.",
    r"X=H_{60}[\mathrm{valid}]",
    M,
    "sae-input",
)
lm_box = x >> box(
    op("LM", (m,), (v,)),
    "LM",
    "Language head",
    "Per-token logits from the normalized final state.",
    r"\mathrm{LM}(H_{80})",
    L,
    "logits",
)
embedding = x >> box(
    op("E", (), (m,)),
    "E",
    "Embedding",
    "Learned lookup into 64 rows. Input token IDs include boundary tokens.",
    r"H_0=E[I]",
    "model 257 269",
    "embedding",
)
final = group(
    x >> ln(False, "layers 662 668"),
    "Final norm",
    "Scale only. The raw state is available separately. The last collected state is normalized.",
    r"H_{80}=\mathrm{LN}_{\gamma}(X_{80})",
    T,
)
# The final 20 blocks continue after the layer 60 branch point.
trunk = stack(20) @ final @ (0, 0) @ (lm_box * ident(x, m))
tap = group(
    select @ sae_box(),
    "Layer 60 readout",
    "The example reads the state after block 60. This branch is optional.",
    r"a=\mathrm{SAE}(H_{60}[\mathrm{valid}])",
    M,
)
save(
    "encoder",
    "ESM C 6B with a layer 60 SAE",
    embedding @ stack(60) @ (0, 0) @ (trunk * tap),
)
update = group(
    tile(
        r"\Delta",
        [(x, m), (x, m)],
        [(x, m)],
        "Subtract",
        "Take the difference of adjacent collected states.",
        r"H_l-H_{l-1}",
        M,
    ),
    "Residual update",
    "The mlp release takes an adjacent-state difference in native esm. Layer zero uses the embedding directly. At layer 80 the upper state includes final normalization.",
    r"\Delta_l=H_l-H_{l-1}",
    M,
)
valid = op(r"\mathrm{valid}", (x, m), (n, m))
save(
    "sae-input",
    "Two SAE input conventions",
    (0, 0, 1)
    @ (
        group(
            valid,
            "State SAE",
            "Uses the selected state directly. Valid special tokens remain.",
            r"H_l[\mathrm{valid}]",
            M,
        )
        * (update @ valid)
    ),
)
standard = box(
    op(r"\mathrm{zscore}", (m,)),
    r"\mathrm{std}",
    "Standardize",
    "Subtract each token’s channel mean, then divide by the sample standard deviation plus epsilon. The correction is one.",
    r"z=(X-\mu)/(\mathrm{std}(X-\mu)+10^{-5})",
    S,
    "standard",
)
encode = group(
    op(r"-b_{\rm dec}", (m,))
    @ box(
        lin(m, c, "W_e"),
        "W_e",
        "Encoder matrix",
        "One learned direction per candidate feature.",
        r"p_j=(z-b)W_{e,:,j}",
        S,
        "encode",
    )
    @ act(r"\mathrm{ReLU}"),
    "Encode",
    "Center by the decoder bias. No separate encoder bias is present.",
    r"p=\max(0,(z-b_{\rm dec})W_{\rm enc})",
    S,
)
sparse = group(
    tile(
        r"\mathrm{TopK}",
        [(c,)],
        [(k,), (k,)],
        "Top 64",
        "Return values and indices for each token.",
        r"v,I=\mathrm{topk}(p,64)",
        S,
    )
    @ tile(
        r"\mathrm{scatter}",
        [(k,), (k,)],
        [(c,)],
        "Scatter",
        "Write the selected values into a zero vector.",
        r"a_{I_j}=v_j",
        S,
    ),
    "Sparse selection",
    "TopK returns values and indices. Scatter places them in an otherwise zero vector. Up to 64 entries can be nonzero.",
    r"a=\mathrm{scatter}(0,I_k,p_{I_k})",
    S,
)
decode = group(
    box(
        lin(c, m, "W_d"),
        "W_d",
        "Decoder matrix",
        "Each active feature contributes a scaled row.",
        r"\sum_j a_j W_{d,j:}",
        S,
        "decode",
    )
    @ op(r"+b_{\rm dec}", (m,)),
    "Decode",
    "The decoder has separate weights. The target is the standardized input.",
    r"\hat z=aW_{\rm dec}+b_{\rm dec}",
    S,
)
loss = group(
    tile(
        r"\mathrm{MSE}",
        [(n, m), (n, m)],
        [(n,)],
        "Mean squared error",
        "Average over channels only.",
        r"\|\hat z-z\|^2/2560",
        S,
    ),
    "Error",
    "One mean squared error for each valid token. The registered readout discards this auxiliary loss.",
    r"\ell=\|\hat z-z\|^2/2560",
    S,
)
readout = box(
    op("a", (c,)),
    "a",
    "Feature readout",
    "The wrapper detaches the code and converts the result to sparse COO. Optional scaling happens on this branch only.",
    r"a\mapsto\mathrm{sparse}(a)",
    M,
    "sae-output",
)
sae = (
    (n >> standard)
    @ (0, 0)
    @ (n >> (encode @ sparse @ (0, 0) @ (readout * decode)))
    @ (ident(n, c) * loss)
)
save("sae", "Layer 60 sparse autoencoder", sae)
save(
    "sae-output",
    "Registered SAE readout",
    group(
        op(r"\mathrm{detach}", (n, c))
        @ group(
            box(
                op("N", (n, c)),
                r"\div\mathrm{max}",
                "Optional scaling",
                "The default skips both scaling operations.",
                r"a_{ij}/\mathrm{max}_j",
                M,
                "idf",
            )
            @ op(r"\times\mathrm{idf}", (n, c)),
            "Optional scaling",
            "Enabled only with normalize_sae=True. Both buffers default to ones when absent.",
            r"a_{ij}\mapsto a_{ij}\,\mathrm{idf}_j/\mathrm{max}_j",
            M,
        )
        @ op(r"\mathrm{COO}", (n, c)),
        "Feature magnitudes",
        "With default settings the detach result goes straight to sparse COO. The output key is layer followed by the layer number.",
        r"a\in\mathbb R^{N\times C}",
        M,
    ),
)
# Expand just block 60 so its residual paths and the SAE tap remain visible together.
fullblock = residual(att, "Self-attention") @ residual(x >> ffn, "SwiGLU")
save("expanded", "One complete transformer block", fullblock)
fulltop = stack(20) @ final @ (0, 0) @ ((x >> lm) * ident(x, m))
fullbottom = group(
    select @ (sae),
    "Layer 60 sparse autoencoder",
    "This readout is optional. The upper output is the feature code. The lower output is the standalone reconstruction loss.",
    r"a,\\ell=\\mathrm{SAE}(H_{60})",
    S,
    "sae",
)
save(
    "complete",
    "ESM C 6B and sparse autoencoder",
    embedding
    @ stack(59)
    @ group(
        fullblock,
        "Block 60",
        "All 80 blocks share this architecture and have distinct parameters.",
        r"X_{60}=B_{60}(X_{59})",
        B,
        "expanded",
    )
    @ (0, 0)
    @ (fulltop * fullbottom),
)


def node(label, a, b, title, desc, eq, ref, link=""):
    return box(op(label, a, b), label, title, desc, eq, ref, link)


def step(label, a, title, desc, eq, ref, link=""):
    return node(label, (a,), (a,), title, desc, eq, ref, link)


def bview():
    return box(
        op("B", (x, m)),
        "B",
        "One block",
        "First attention, then the gated feed-forward network. Each update is scaled.",
        r"B_l:X_{l-1}\mapsto X_l",
        B,
        "block",
    )


save(
    "stack",
    "Eighty transformer blocks",
    group(
        bview(),
        "Repeated block",
        "A different set of parameters is learned at each depth.",
        r"X_l=B_l(X_{l-1})",
        T,
        "",
        80,
    )
    @ (0, 0)
    @ (final * ident(x, m)),
)
save(
    "delta",
    "What changes in one block",
    (0, 0)
    @ (block * ident(x, m))
    @ tile(
        r"\Delta",
        [(x, m), (x, m)],
        [(x, m)],
        "Interior difference",
        "This identity applies at boundaries 1 to 79. H80 includes final normalization.",
        r"H_l-H_{l-1}=(A_l+F_l)/s",
        M,
    ),
)
save(
    "tokens",
    "From residues to token IDs",
    group(
        op(r"\mathrm{ID}", (rseq,)),
        "Character lookup",
        "The two alanines in AGA receive the same ID.",
        r"\mathrm{AGA}\mapsto[5,6,5]",
        "tokenizer 10 46",
    )
    @ group(
        op(r"\mathrm{CLS},\mathrm{EOS}", (rseq,), (x,)),
        "Boundary tokens",
        "Add IDs 0 and 2. Right padding in the example uses ID 1.",
        r"[0,5,6,5,2]",
        "tokenizer 100 120",
    ),
)
save(
    "mask",
    "Which keys are visible",
    group(
        op(r"I\ne1", (y,)),
        "Valid keys",
        "The default mask hides padding keys. Explicit packed sequence IDs instead require equal group IDs.",
        r"V_j=[I_j\ne1]",
        "model 436 487",
    )
    @ node(
        r"M",
        (y,),
        (x, y),
        "Broadcast over queries",
        "The mask is independent of the head. The diagram shows the logical mask, which may be broadcast without allocating a matrix.",
        r"M_{ij}=0\ \mathrm{if}\ V_j,\quad-\infty\ \mathrm{otherwise}",
        A,
    ),
)
codes["q"] = "qkv_width"
sizes["q"] = 7680
q = axis("q")
codes["w"] = "gate_up_width"
sizes["w"] = 13824
w = axis("w")
save(
    "qkv",
    "Packed query, key and value",
    x
    >> (
        lin(m, q, "W_{QKV}")
        @ tile(
            r"\mathrm{split}",
            [(q,)],
            [(m,), (m,), (m,)],
            "Three slices",
            "Take consecutive slices of 2,560 channels. Q and K are normalized next.",
            r"[Q,K,V]=zW_{QKV}^{T}",
            A,
        )
    ),
)
save(
    "merge",
    "Combining forty heads",
    x
    >> (
        node(
            r"\mathrm{concat}",
            (h, d),
            (m,),
            "Concatenate",
            "Restore the model width at each query position.",
            r"40\cdot64=2560",
            A,
        )
        @ lin(m, m, "W_O")
    ),
)


def center():
    return step(
        r"-\mu",
        m,
        "Center channels",
        "Subtract the mean of one token across its model channels.",
        r"u_i=z_i-\frac1m\sum_j z_j",
        "layers 315 342",
    )


def normalize(bias):
    t = (
        center()
        @ step(
            r"\div\sqrt{\nu+\epsilon}",
            m,
            "Population variance",
            "Average the squared centered coordinates. Add epsilon before the square root.",
            r"\nu=\sum_i u_i^2/m,\quad \epsilon=10^{-5}",
            "layers 315 342",
        )
        @ step(
            r"\times\gamma",
            m,
            "Gain",
            "One learned multiplier per channel.",
            r"y_i=\gamma_i u_i/\sqrt{\nu+\epsilon}",
            "layers 408 423" if not bias else "layers 315 342",
        )
    )
    if bias:
        t = t @ step(
            r"+\beta",
            m,
            "Offset",
            "One learned offset per channel.",
            r"y_i\gets y_i+\beta_i",
            "layers 315 342",
        )
    return x >> t


save("norm", "LayerNorm with an offset", normalize(True))
save("scale-norm", "Scale-only LayerNorm", normalize(False))
rotpair = tile(
    r"R(\theta)",
    [(r,), (r,)],
    [(r,), (r,)],
    "Rotate each coordinate pair",
    "Pair j uses position p and channels j and j + 32. The outputs are the first and second rotated halves.",
    r"\theta=p\,10000^{-2j/64},\quad(a,b)\mapsto(a\cos\theta-b\sin\theta,b\cos\theta+a\sin\theta)",
    R,
)
save(
    "pair",
    "Rotating the two halves",
    group(
        rotpair,
        "32 pairs per head",
        "The upper output is a cos θ − b sin θ. The lower is b cos θ + a sin θ.",
        r"R_p(a,b)",
        R,
    ),
)
save(
    "softmax",
    "One attention row",
    group(
        op(r"-\max", (y,)) @ act(r"\exp") @ op(r"\div\sum", (y,)),
        "Normalize over keys",
        "Subtracting the row maximum is a numerically stable way to express this softmax. Blocked positions receive zero probability in valid rows.",
        r"p_j=\exp(s_j-s_*)/\sum_k\exp(s_k-s_*)",
        A,
    ),
)
save(
    "up",
    "Two halves of the first MLP projection",
    x
    >> (
        lin(m, w, "W_1")
        @ tile(
            r"\mathrm{split}",
            [(w,)],
            [(f,), (f,)],
            "Gate and value",
            "The first half becomes the gate. The second half bypasses SiLU.",
            r"[g,u]=W_1 z",
            F,
        )
    ),
)


def gated(a, label, eq, ref):
    return x >> ((0, 0) @ ((a >> act(label)) * ident(a)) @ ops.Einops.template(eq))


save(
    "silu",
    "SiLU inside the gate",
    group(
        gated(f, r"\sigma", "f, f -> f", F),
        "Sigmoid times input",
        "Each gate coordinate multiplies its own sigmoid before it meets the value branch.",
        r"\mathrm{SiLU}(g)=g/(1+e^{-g})",
        F,
    ),
)
save(
    "gelu",
    "GELU inside the language head",
    group(
        gated(m, r"\Phi", "m, m -> m", L),
        "Gaussian CDF times input",
        "The default GELU uses the standard normal cumulative distribution function.",
        r"\mathrm{GELU}(z)=z\Phi(z)",
        L,
    ),
)
save(
    "vocab",
    "From channels to logits",
    x
    >> (
        lin(m, v, "W_{out}")
        @ step(
            r"+b",
            v,
            "Decoder bias",
            "The 64 slots are untied from the embedding table. Softmax is outside the returned logits.",
            r"L_i=W_{out}z_i+b",
            L,
        )
    ),
)
save(
    "standard",
    "Standardizing one SAE input",
    n
    >> (
        step(
            r"-\mu",
            m,
            "Center",
            "Compute one mean for each valid token.",
            r"u=x-\mathrm{mean}(x)",
            S,
        )
        @ step(
            r"\div(s+\epsilon)",
            m,
            "Sample standard deviation",
            "The denominator uses correction one. Epsilon is outside the square root.",
            r"s=\sqrt{\sum_i u_i^2/(2560-1)},\quad z=u/(s+10^{-5})",
            S,
        )
    ),
)
save(
    "encode",
    "Candidate feature magnitudes",
    n
    >> (
        op(r"-b_{dec}", (m,))
        @ lin(m, c, "W_e")
        @ group(
            act(r"\mathrm{ReLU}"),
            "Rectification",
            "Set negative preactivations to zero before ranking.",
            r"p=\max(0,(z-b_{dec})W_e)",
            S,
        )
    ),
)
save(
    "topk",
    "Values and indices",
    tile(
        r"\mathrm{top}\ 64",
        [(n, c)],
        [(n, k), (n, k)],
        "Select",
        "The upper tensor holds the selected magnitudes. The lower holds their feature indices.",
        r"v,I=\mathrm{topk}(p,64)",
        S,
    )
    @ tile(
        r"\mathrm{scatter}",
        [(n, k), (n, k)],
        [(n, c)],
        "Restore feature positions",
        "Start with zeros and write each value at its selected index. Selected zeros remain zero.",
        r"a_{I_j}=v_j",
        S,
    ),
)
save(
    "decode",
    "Reconstructing a token",
    n
    >> (
        lin(c, m, "W_d")
        @ step(
            r"+b_{dec}",
            m,
            "Restore the offset",
            "The decoder bias is the same vector subtracted before encoding.",
            r"\hat z=\sum_j a_j W_{d,j:}+b_{dec}",
            S,
        )
    ),
)
save(
    "error",
    "Reconstruction error by token",
    tile(
        r"\hat z-z",
        [(n, m), (n, m)],
        [(n, m)],
        "Compare",
        "The target is the standardized input.",
        r"e=\hat z-z",
        S,
    )
    @ act(r"(\cdot)^2")
    @ (
        n
        >> node(
            r"\mathrm{mean}",
            (m,),
            (),
            "Reduce channels",
            "One scalar loss per token.",
            r"\ell_i=\sum_j e_{ij}^2/2560",
            S,
        )
    ),
)
save(
    "idf",
    "Optional feature weighting",
    n
    >> (
        step(
            r"\div\max_j",
            c,
            "Scale each feature",
            "The maximum is a stored per-feature buffer.",
            r"u_{ij}=a_{ij}/\mathrm{max}_j",
            M,
        )
        @ step(
            r"\times\mathrm{idf}_j",
            c,
            "Apply IDF",
            "The released wrapper initializes missing buffers to ones.",
            r"v_{ij}=u_{ij}\mathrm{idf}_j",
            "sae 121 133",
        )
    ),
)
save(
    "values",
    "A weighted sum of values",
    group(
        ops.Einops.template("h x y, y h d -> x h d"),
        "Contract key positions",
        "The attention probability and value share the key index y. It disappears in the sum.",
        r"Y_{ihd}=\sum_j P_{hij}V_{jhd}",
        A,
    ),
)
save(
    "residual",
    "Adding one branch to the residual",
    group(
        (
            ident(x, m)
            * (
                x
                >> step(
                    r"\div s",
                    m,
                    "Depth scale",
                    "Divide only the branch update.",
                    r"s=\sqrt{80/36}",
                    "layers 650 663",
                )
            )
        )
        @ ops.AdditionOp.template(),
        "Skip and update",
        "The upper input is the residual stream. The lower input is the attention or MLP output.",
        r"R_{out}=R_{in}+U/s",
        B,
    ),
)

# Package all pages into a single offline HTML file.

if sorted(registry) != sorted(names):
    raise ValueError("The navigation tree must contain each diagram once")
(out / "order.json").write_text(json.dumps(names))
(out / "diagram-shapes.txt").write_text("\n".join(shapes) + "\n")
pages = {key: (out / f"{key}.html").read_text() for key in names}
scripts = {f.name: f.read_text() for f in sorted(Path("vendor").glob("*.js"))}
payload = json.dumps([registry, tree, pages, scripts], ensure_ascii=True).replace(
    "<", r"\u003c"
)
credits = "\n".join(f.read_text() for f in sorted(Path("vendor").glob("*.txt")))
reader = Path("reader.html").read_text()
assert reader.count("NCD_DATA") == reader.count("NCD_CREDITS") == 1
(out / "index.html").write_text(
    reader.replace("NCD_DATA", payload).replace("NCD_CREDITS", html.escape(credits))
)
print(f"Built {len(pages)} diagrams. Open out/index.html.")
