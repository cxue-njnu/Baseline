# MS-SSA-HGCN Original Implementation Audit

**TASK_ID:** MS_SSA_HGCN_V22_PROTOCOL_ALIGNED_BASELINE_REPRODUCTION_V1
**Author:** baseline reproduction agent
**Status:** COMPLETE (source snapshot fully read)

## Source snapshot
- ZIP: `E:\seizure pred\MS_SSA_HGCN-main.zip`
- SHA256: `B5A9A8DAF8366C7384A436E62D5694A3E34C11128459EB787B880E6E6F54A4CF`
- ORIGINAL_SOURCE_SNAPSHOT: `baseline_ms_ssa_hgcn_v22\source_original\MS_SSA_HGCN-main\`
- Repository author: QinYongKang; 'MS-SSA-HGCN... hybrid graph convolutional network for Seizure Prediction', CHB-MIT.

---

## A1. Original input - RAW EEG TIME SERIES (decisive)

Model input is raw multi-channel EEG in the time domain.

Tensor shape fed to MS_SSA_HGCN.forward:
- (B, 1, C, T)
- B = batch
- C = 18 channels (model.num_channels = input_channels = 18)
- T = time samples = 5 * 256 = 1280 (default window 5 s at 256 Hz after resampling)

Evidence:
- preprocessing/edf_reader.py: reads EDF via MNE, filter(0,64) low-pass, notch line freq, resample(256), returns raw (samples, channels) signal matrix.
- preprocessing/data_processor.py: extracts raw clips raw_data[start*256:end*256] → (clips,time,channels) saved as .npy.
- datasets/train_loader.py: transpose → (clips,channels,time), then data[:,np.newaxis,:,:] → (clips,1,channels,time).
- models/mtfe.py InputProjection: nn.Conv2d(1, out, kernel=(1,3)) — expects 1 input channel (univariate time), 3-tap temporal conv. Mathematically requires raw time samples, not a spectral tensor.
- The multi-scale spectral decomposition is learned internally in MTFE (WaveletTransform, HaarWaveletDownsample via pytorch_wavelets, TemporalDownsample/CascadedBilateralSSM).

Raw input is NOT STFT/wavelet-in/PSD/connectivity. It is raw EEG. No precomputed frequency representation is consumed.

## A2. Original graph construction
- Nodes = electrodes (18). Layout computed via MNE standard_1020 montage in models/msgcn.py compute_electrode_positions.
- Adjacency is hybrid (static + dynamic + positional), largely sample-specific + partially trainable:
  - adj_weights (nn.Parameter eye(18), softmax): trainable static component.
  - dynamic_adj = similarity_net(node_i,node_j): MLP per-sample (B,18,18) similarity — sample-specific dynamic edge.
  - pos_adj = softmax(1/dist): fixed positional distance^{-1} times trainable pos_factor (init 0.5).
  - combined = static + dynamic + pos_factor*pos → row-softmax → symmetric degree-normalized adjacency.
- NOT Pearson/PLV/coherence (that is V2.2's FC, not original).
- Hierarchical: global graph over 5 scale/band nodes + 5 local graphs over 18 electrodes.

## A3. Spectral branch
- No external spectral branch; computed inside MTFE.
- InputProjection → learned 1-D conv embedding of raw time.
- WaveletTransform: strided conv kernel (1,8) stride (1,2), split low/high, spectral + frequency attention.
- 5 branches gamma/beta/alpha/theta/delta; each WaveletTransform + TemporalDownsample (stride 4,8,16,32,32) + HaarWaveletDownsample.
- Exact Hz cutoffs of the 5 bands: SOURCE_NOT_CONFIRMED.

## A4. Temporal branch (SSM/Mamba)
- StateSpaceLayer: manually implemented S4-like SSM (learnable A,B,C,D), recurrent scan over time, GELU, LayerNorm. LTI SSM, not selective Mamba (no input-dependent B/C/Delta).
- CascadedBilateralSSM: two 2-D depthwise branches + ChannelAttention + SpatialAttention + 1-D dw conv + SSM, forward and flipped (bilateral).
- TemporalDownsample: conv downsample + CascadedBilateralSSM.
- Multiscale via 5 band branches with 3 transforms each. Exact hidden dim / seq-length mapping: partly SOURCE_NOT_CONFIRMED (auto-shaped from T=1280).

## A5. Sparse attention
- MultiLevelSparseAttention: num_heads=9, self-attention over flattened (h*w) space-time tokens per channel-group, learnable temperature.
- Sparse rule: top-k mask at 4 levels (C/2, 2C/3, 3C/4, 4C/5), weighted by learnable attn_weight1..4.
NaN
- FeatureSelectionModule: MLA-FS per band, adaptive avg-pool to (18,1), concat.

## A6. HGCN
- Hierarchy: global graph over 5 band nodes + 5 local graphs over 18 electrode nodes.
- Local: 5 GraphConvolutionLayer (adj (B,18,18), x (B,dim,18)). Representative = channel mean.
- Global: scale_nodes (B,5,dim) → MultiHeadAttentionLayer → global graph → global GCN.
- Local outputs enhanced by global scale info (multiply) → enhanced_feature.
- Readout: importance nets nn.Linear(num_channels,1) per band → (B,5,1); classifier to (B,2) logits.
- Graph conv = message passing (adj @ X @ W + b).

## A7. Training
- Optimizer Adam, lr=config.learning_rate, weight_decay=config.weight_decay (values SOURCE_NOT_CONFIRMED).
- Scheduler StepLR(step_size=20,gamma=0.1).
- Loss CrossEntropyLoss(sum) or FocalLoss(gamma=2).
- Early stopping on validation AUC, patience from config; gated by validate_during_training.
- Class balance via loader random matching (not loss weights by default).
- Batch default 256 (200 for patients 20,21); epochs from config (SOURCE_NOT_CONFIRMED).
- Augmentation: custom split-shuffle-recombine of preictal.
- Seeds via set_random_seed (torch/cudnn/np/random).

## A8. Original paper protocol
- Leave-One-Seizure-Out (LOOCV), patient-specific (README per-patient train/test).
- clip default window 5 s. Ictal included into preictal (use_ictal).
- CLI defaults: preictal_interval 15 min, sfreq 256, window 5 s, preictal_step 1 s, interictal_step 1 s, seed 20010910.
- interictal_interval=90, postictal_interval=120 in CHBDataProcessor.
- 4h interictal exclusion NOT implemented in source; fixed non-seizure file set.
- Reported metrics: acc/sens/spec/prec/F1/AUC.

### SOURCE_NOT_CONFIRMED
- Hz cutoffs of 5 bands.
NaN
- data/processed/chb layout + seizure-supplement (referenced, not bundled).