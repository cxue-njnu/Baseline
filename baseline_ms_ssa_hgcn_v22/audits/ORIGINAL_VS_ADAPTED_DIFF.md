# ORIGINAL_VS_ADAPTED_DIFF — MS_SSA_HGCN_STFT_V22

**TASK_ID:** MS_SSA_HGCN_V22_STFT_NATIVE_METHOD_REPRODUCTION_V3
**Owner decision:** STFT_ONLY_AUTHOR_METHOD_MATCHING
**Package:** source_adapted/ms_ssa_hgcn_stft_v22/

## 1. What was reused verbatim (author source, no functional change)
| Author file | Status | Notes |
|---|---|---|
| models/mlafs.py -> mlafs.py | VERBATIM | FeatureSelectionModule + MultiLevelSparseAttention (sparse top-k 4-level attention, 9 heads) |
| models/msgcn.py -> msgcn.py | ADAPTED (only mne import) | GraphConstructor / GraphConvolution / MSGCN math unchanged |
| models/mtfe.py -> mtfe.py | VERBATIM (as library) | Reused StateSpaceLayer, CascadedBilateralSSM, TemporalDownsample (from the original MTFE), NOT the raw-EEG MTFE front-end itself |
| models/loss.py -> loss.py | VERBATIM | FocalLoss / CrossEntropyLoss |
| models/network.py ClassificationHead -> network_stft_v22.py | VERBATIM | conv1->conv2 (author applies no ELU in forward; preserved) |

## 2. What was replaced / adapted (documented)
| Change | Why | Architecture vs protocol | Math affected? |
|---|---|---|---|
| Raw-EEG MTFE front-end replaced by STFTNativeMTFE (mtfe_stft_native.py) | V2.2 read-only input is (B,53,18,70) log-magnitude STFT; no raw EEG exists. This is the single main adaptation the Owner authorized (STFT_ONLY_AUTHOR_METHOD_MATCHING). | Protocol adaptation (input front-end) | Only the front-end; downstream shapes designed to match the author so MLA-FS/MSGCN/classifier reuse is exact |
| msgcn.py mne dependency replaced by deterministic standard_1020 positional table (electrode_positions.py) | mne not installed; network to PyPI blocked. Graph construction METHOD (1/dist on standard_1020 nodes) preserved. | Adaptation (dependency) | No — same distance-affinity method; numeric coords may differ by a rigid transform from a specific mne build |
| Model forward no longer returns aux tensors (mtfe_output/graph/adj) | Task wants plain logits for the V2.2 pipeline | Protocol | No |

## 3. STFT-native front-end design (faithful mapping of the author's 6 methods)
Input (B, T=53, C=18, F=70) -> per 5 contiguous frequency bands -> (B,27,18,53).
Each band: 3 streams concatenated (27 = 9x3), mirroring the author's 'downsample-SSM + haar + wavelet' 3-stream concat:
- stream1 spectral : 1x1 conv over freq bins (frequency representation)
- stream2 temporal : temporal 1D conv + author CascadedBilateralSSM (state-space temporal modeling)
- stream3 multiscale: author TemporalDownsample (SSM) + adaptive pooling (multi-scale temporal)
Downstream (author, exact): FeatureSelectionModule(input_dim=27, num_heads=9, output_dim=96) -> concat 5 bands (B,480,18,1) -> reshape (B,96,5,18)->(B,480,1,18) -> MSGCN(dim=96,num_channels=18) -> ClassificationHead -> (B,2).

## 4. Mapping to the 6 core methods (Owner protocol Section: core methods)
1. multi-scale spectral representation -> 5 frequency bands (spectral stream, multiscale TemporalDownsample)
2. multi-scale temporal / state-space modeling -> CascadedBilateralSSM + TemporalDownsample over time axis
3. multi-level sparse attention -> author MultiLevelSparseAttention (verbatim)
4. feature-derived hierarchical graph -> author GraphConstructor (verbatim): static+dynamic+pos
5. local electrode graph + global cross-band graph -> author MSGCN (verbatim): 5 local 18-node + 1 global 5-node
6. classification head -> author ClassificationHead (verbatim)

## 5. Architecture fidelity
**ARCHITECTURE_FIDELITY = HIGH**
Justification: the only structural change is the input front-end (raw EEG -> STFT-native), which the Owner explicitly authorized (STFT_ONLY_AUTHOR_METHOD_MATCHING). All downstream core methods (sparse attention, hierarchical graph, local+global graphs, classifier) reuse the author source verbatim. The MSGCN, MLA-FS, classifier, and loss are mathematically identical to the author's.

## 6. Parameter count (seed42 config, feature_dim=96, 18 nodes)
- TOTAL_PARAMS = 365,066 ; TRAINABLE_PARAMS = 365,066
- MTFE adapter (5-band STFT-native): 55,030
- MLA-FS (sparse attention): 5,521
- MSGCN (hierarchical graph): 281,233
- ClassificationHead: 23,282

(For paper comparison: G2/G2_stable/G3prime/G3_prime2 counts are computed by the V2.2 runner; the MS-SSA-HGCN-STFT count above is a method-comparison datapoint, not used to alter the model.)