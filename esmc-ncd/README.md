# ESM C 6B neural circuit diagrams

Trace a token through ESM C 6B, from its embedding to the language head or the sparse autoencoder attached to layer 60. The 35 connected diagrams show which tensor axes move through each operation. They are written in [pyncd](https://github.com/mit-zardini-lab/pyncd) and rendered with [tsncd](https://github.com/mit-zardini-lab/tsncd).

**[Download the offline viewer](https://github.com/Danialgharaie/esmc-ncd/raw/refs/heads/main/docs/index.html)** · [Browse the 35-page PDF](docs/circuits.pdf) · [Read the diagram source](build.py)

![Two branches from the ESM C 6B encoder lead to the final representations and logits, and to layer 60 sparse features.](docs/encoder.webp)

## Explore the model

Save the HTML file as `index.html` and open it in a browser. It includes the diagrams and renderer. No server, model weights or Python installation is needed.

- **Follow a token.** Open a gold block to see its operations. Select an axis in the legend to trace it. Drag to pan and use Fit to restore the view.
- **Inspect attention.** Open the transformer block, then multi-head attention. Follow the 2,560 channels as they split into 40 heads of width 64. Open the rotary embedding to see the 32 coordinate pairs.
- **Follow the SAE branch.** From the overview, open the layer 60 sparse autoencoder. The encoder scores 16,384 features and keeps 64 entries per valid token. The top-k view separates the selected values from their dictionary indices.
- **See the whole circuit.** Full circuit expands block 60 between groups of 59 and 20 distinct blocks. A group count denotes separate blocks with their own parameters.

Append `#attention`, `#complete` or `#sae` to the viewer URL to start at a specific diagram. [tree.py](tree.py) lists the navigation keys.

## Build and check

Use Git, Make and [uv](https://docs.astral.sh/uv/) from the repository root.

```sh
make setup
make check
```

Setup creates a Python 3.14 environment and checks out the pinned pyncd revision in `.pyncd/`. The generator assigns fresh internal identifiers on each run. The build writes a self-contained `out/index.html` and one HTML file per diagram. The checks compare the generated axis signatures with [the reference signatures](docs/diagram-shapes.txt), verify legend sizes and check internal diagram links.

To change a diagram, edit its expression in [build.py](build.py). When adding a new diagram, register it with `save` and add its key to [tree.py](tree.py). Review changes to `out/diagram-shapes.txt` before updating the reference signatures.

### Browser tests and static figures

Install Node.js 20 or newer, Chrome or Chromium, and Poppler for the print exports. Set `CHROME` to the browser executable if it is outside `/usr/bin/google-chrome`.

```sh
npm ci
make test
make export
```

The browser test visits every diagram with networking disabled and checks navigation and formula rendering. The export command writes numbered PNG, SVG and PDF files under `out/` and combines the PDFs into `out/circuits.pdf`.

## Scope and sources

The diagrams describe the native padded inference path. The batch axis is implicit. The symbol `n` counts valid token positions flattened across a batch. Packed projections may appear as separate logical branches. The SAE reconstruction loss belongs to the standalone SAE and is discarded by the registered model wrapper.

The [original shape verification](docs/verification.txt) records a meta-device check against 1,048 tensor names and 6,352,005,184 parameters. The viewer illustrates the computation without running inference. The [SAE configuration inventory](docs/variants.json) records 33 configurations and revisions. The worked example uses the layer 60 hidden state.

- [Biohub model source](https://github.com/Biohub/esm/tree/0e49787c701f63416d39b0007a2ee4269e740620/esm/models/esmc), [6B configuration](https://huggingface.co/biohub/ESMC-6B/blob/17c95870d5a8f28aca5b01978d2a3a56af567dda/config.json) and [tensor index](https://huggingface.co/biohub/ESMC-6B/blob/17c95870d5a8f28aca5b01978d2a3a56af567dda/model.safetensors.index.json)
- [Layer 60 sparse autoencoder](https://huggingface.co/biohub/ESMC-6B-sae-layer60-k64-codebook16384)

## Credits

The diagram shell and navigation helper are adapted from the [RFD4-Proteina architecture diagrams](https://rfd4-proteina.org/latest/architecture/index.html). The renderer bundle and adapted files are in [vendor](vendor/). See the [RFD4 BSD license](vendor/RFD4-LICENSE.txt) and [third-party notices](vendor/THIRD_PARTY_NOTICES.txt) for credits and pinned revisions.
