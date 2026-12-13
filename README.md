# ESM C 6B neural circuit diagrams

Open index.html directly in a browser. It contains the renderer and all 13 diagrams. No server, network connection or Python environment is needed to view them. The source links open online. The other HTML files share the adjacent JavaScript files.

Select 02 for the complete circuit. It shows the first 59 blocks as a counted group, block 60 in detail and the remaining 20 as another counted group. The lower branch reads the state at 60. Outputs from top to bottom are token logits, final normalized representations, the sparse code and the standalone SAE reconstruction error. The registered encoder returns the features from the SAE and discards its error. The example uses an unmasked sequence, required by the registered SAE path.

Use 05 for a larger view of the expanded block and 06 for the three attention branches. Click a yellow block to descend. Click a legend row to hold an axis highlight. Drag to pan. Press 0 to fit. Use the drop-down or browser history to navigate.

## Assets

Each numbered figure is available as a PNG at twice the native resolution, a vector PDF and an SVG with outlined text. The PNGs and vector files are static. The complete circuit is intentionally wide. Use the interactive viewer for small screens. The static figures show the same legend as the browser.

## Fidelity

The expressions document Biohub's native esm padded inference path. Batches are implicit. The scalar mask operation in the attention core represents the additive mask. QKV and gate/up branches represent slices of packed projections. Arguments such as position indices and the padding mask are implicit in the operations that use them. The figures are declarative illustrations, not an executable implementation. They omit kernel details, training, classifiers and alternate execution paths.

The published configurations, tensor index and shape-only verification are documented in verification.txt and variants.json. The 33 SAE configuration records cover all-layer state and update families and 30 layer-60 variants. The example uses 16,384 features and k = 64. The release called mlp takes differences of collected states in this implementation. At the last boundary the upper state includes the final normalization. At boundary zero the wrapper uses the embedding directly.

The architecture check used PyTorch meta tensors. It matched 1,048 published names and 6,352,005,184 total parameters. Individual shapes were derived from the source. No weights were retrieved or evaluated. This check does not prove numerical equivalence or automatically verify each drawing. The implementation and index include biases for the two pre-normalizations in each block and in the language head despite the broader statement about biases in the model card.

- [Native implementation](https://github.com/Biohub/esm/tree/0e49787c701f63416d39b0007a2ee4269e740620/esm/models/esmc)
- [Model configuration](https://huggingface.co/biohub/ESMC-6B/blob/17c95870d5a8f28aca5b01978d2a3a56af567dda/config.json)
- [Tensor index](https://huggingface.co/biohub/ESMC-6B/blob/17c95870d5a8f28aca5b01978d2a3a56af567dda/model.safetensors.index.json)

## Rebuild

The source folder contains the pyncd expressions, page template, packer and export script. In a separate working directory, copy the contents of source into the working directory. Create an out folder containing the two JavaScript files, RFD4-LICENSE.txt and THIRD_PARTY_NOTICES.txt from this package. Clone [pyncd](https://github.com/mit-zardini-lab/pyncd/tree/263734d63c2e3c63a2252b646429c9a2d11f3e5a) into pyncd at the linked commit. With Python 3.14 and websockets installed, run python build.py and python pack.py. For optional static export use Node with playwright-core, Chrome and Poppler. Adjust the Chrome executable and working directory in render.cjs for your system, then run node render.cjs and pdfunite out/pdf/*.pdf out/circuits.pdf.

## Credits

The reference is the [RFD4-Proteina architecture explorer](https://rfd4-proteina.org/latest/architecture/index.html). This package uses the same [tsncd build](https://github.com/mit-zardini-lab/tsncd/tree/5b5d554c52966355ad851d2209df90b26d2a1669) and pyncd revision listed in the reference notices. The original embedding helper and page shell have been adapted for offline navigation, dark defaults and the wide figure. See the included license and notices.
