/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
SPDX-License-Identifier: Apache-2.0
Source: https://github.com/Llaminar/ml-research
-/

-- Shared elementary algebraic and inequality helpers
import MLResearch.Common

-- QFN multi-token prediction prefix-tree optimizations, hardware tiling, GDN epochs, and survival intervals
import MLResearch.MTPPrefixTree
import MLResearch.MTPTileAndThroughput
import MLResearch.MTPGdnEpochTree
import MLResearch.MTPSurvivalInterval

-- QFN sparse attention: complexity, tiled selection, certified pruning, and selected KV reuse
import MLResearch.QSAComplexityAndScaling
import MLResearch.QSATiledDeepSelect
import MLResearch.QSACertifiedQuantizedIndex
import MLResearch.QSAGeometricZonotopePruning
import MLResearch.QSABlockUnionAndSoftmax

-- Sparse-attention moonshots: index geometry, tile substitution, and softmax error
import MLResearch.QSAMoonshotHadamardQuant
import MLResearch.QSAMoonshotMinimaxTile
import MLResearch.QSAMoonshotSoftmaxBounds
import MLResearch.QSAMoonshotSphericalCap

-- Exact zero-loss attention shortcuts and dead-work elimination
import MLResearch.QSAExactDeadWorkAndSchedule
import MLResearch.QSAExactIEEEUnderflowAndAbsorption
import MLResearch.QSAExactQuantizedRoundingSkip
import MLResearch.QSAExactLazyRescaleAndPrefixShare

-- Gated DeltaNet (GDN) advances: zero-history WY fusion, Tree-WY/block inverse stability, and contractive quantization
import MLResearch.GDNFusedWYAndParallelScan
import MLResearch.GDNTreeWYAndBlockInverse
import MLResearch.GDNContractiveQuantAndDecay

-- KV-cache moonshots: MTP cross-row union, prefill fusion, split RoPE/NoPE Hadamard compression, and GQA value skipping
import MLResearch.KVMTPCrossRowUnionAndPrefill
import MLResearch.KVSplitHadamardAndGQAValueSkip

-- Near-linear certified full GQA attention: post-ETH OV barrier, affine-lattice collapse, secant multipole, Nyström & shared proposals
import MLResearch.GQANearLinearBarriersAndLattice
import MLResearch.GQACertifiedSecantMultipole
import MLResearch.GQALandmarkNystromAndSharedProposal

-- Training-free attention projection compute reduction: gauges, folds, gate/recurrence certificates, subspace compression & sharp-head margins
import MLResearch.ProjectionAlgebraAndGauges
import MLResearch.ProjectionGateAndRecurrenceCerts
import MLResearch.ProjectionSubspaceBilinearAndMargin

-- Training-free MoE FFN, sparse SwiGLU, HyperConnections, and terminal prefill optimization
import MLResearch.SparseSwiGLUAndMoEGauge
import MLResearch.MoERouterTilingAndSubspace
import MLResearch.HyperConnectionAndTerminalPrefill

-- Training-free activation & HyperConnection traffic reduction: rank-1 trunk deltas, H_4 coding, centroid bounds, H_64 collectives & parallel HC
import MLResearch.HCDeltaTrunkAndBranchCoding
import MLResearch.HCCentroidAndRMSNormBounds
import MLResearch.TPCollectiveHadamardAndParallelHC

-- Training-free frontier inference wave (Tracks 11–15): GDN undo-log & self-speculation, lossless weight entropy & AM–GM allocation,
-- MoE lookahead prefetch & bit-exact Ozaki/superaccumulators, zero-AllGather distributed sampling & vocab bounds, continuous batching & PLE packing
import MLResearch.GDNUndoLogAndSelfSpeculation
import MLResearch.LosslessWeightEntropyAndAllocation
import MLResearch.MoEPrefetchAndExactSuperaccumulators
import MLResearch.DistributedSamplingAndVocabBounds
import MLResearch.ContinuousBatchingAndPLEPacking

-- Frontier architecture, serving & decoding wave (Tracks 16–21): DeepSeek MLA/MXFP4/NVFP4/V4 exact path, constrained bridges & reasoning stop,
-- disaggregated PD & DeepEP, VLM token merging & M-RoPE, Stream-K/TMA/D4-E8 lattice/LUT-GEMM, Jacobi & multi-draft optimal transport
import MLResearch.MLAGaugeMicroscalingAndExactPath
import MLResearch.ConstrainedBridgesAndReasoningStop
import MLResearch.DisaggregatedPDAndDeepEP
import MLResearch.VLMTokenMergingAndMRoPE
import MLResearch.StreamKPipelineAndLatticeLUT
import MLResearch.JacobiDecodingAndMultiDraftOT

-- Bit-exact & batch-invariant decode-latency wave (Tracks 22–26): dynamic canonical decode DAGs & associative integer-block MoE grouping,
-- transactional heterogeneous multi-source speculation & exact rollback, reversible-residual GDN undo & native-tile register streaming,
-- exact stripe-level collective overlap & multi-request canonical peer transport, speculative carry-coalescing & demand-driven certified screening
import MLResearch.CanonicalDecodeDAGAndExactMoE
import MLResearch.TransactionalHeterogeneousMTP
import MLResearch.ReversibleGDNUndoAndTileStream
import MLResearch.StripeCollectiveOverlapAndPeer
import MLResearch.CarryCoalescingAndCertifiedHead

-- MI50 (gfx906) prefill moonshots & practical fast matmul wave (Tracks 27–32): unpack-once int8 slabs, v_dot4/v_dot2 lifting & certified router,
-- off-CU SDMA microbatching & split barriers, inter-sublayer HC fusion & Layer-0 deduplication, certified top-k' MoE & MI50 WY chunking,
-- practical fast bilinear matrix multiplication (Brent/Karstadt–Schwartz/flip-graph/v_dot4 integer Strassen & galactic 9/4 barrier)
import MLResearch.MI50UnpackAmortizationAndSlab
import MLResearch.MI50Dot4LiftingAndCertifiedRouter
import MLResearch.MI50SDMAMicrobatchAndBarriers
import MLResearch.MI50HyperConnectionFusion
import MLResearch.PrefillMoEPruningAndSparseGDN
import MLResearch.PracticalFastMatmulAndMI50GEMM

-- Exhaustive quantization codebook optimal decode & cross-architecture dispatch wave (Tracks 33–37, all 23 Llaminar formats × GEMV/GEMM × MI50/7900XTX/3090):
-- uniform/asymmetric packed-integer, split-bitplane zero-LDS scatter, 16-entry nibble-LUT register permutes, large IQ grid VQ & parity ROM,
-- and unified 138-cell cross-architecture dispatch matrix
import MLResearch.CodebookUniformPackedOpt
import MLResearch.CodebookBitplaneOpt
import MLResearch.CodebookNibbleLUTOpt
import MLResearch.CodebookGridVQOpt
import MLResearch.CrossArchCodebookDispatch

-- Nearer-linear long-context GQA scaling via OpenAI, Anthropic, and DeepMind Lean transfers (Tracks 38–43):
-- tropical–softmax splitting & lopsided heavy-hitters, shifted Chebyshev–Bernstein prefix-sum GQA & Alon rank barriers,
-- Dobrushin sink contraction & QJL audit, anisotropic orthogonal-complement projected trees & polar entropy barriers,
-- unified 4-tier H-GQA & Llaminar b175b9e5 audit, and adjacent-field transfers (Whitney dyadic, spherical t-designs, W1 coresets, E8/HOSVD/Rudin–Shapiro)
import MLResearch.GQATropicalLopsidedAndTensorCuts
import MLResearch.GQAChebyshevRankAndDFT
import MLResearch.GQADobrushinSinkAndQJL
import MLResearch.GQAAnisotropicCoveringAndSketch
import MLResearch.GQAHybridNearLinearAndLlaminar
import MLResearch.GQAAdjacentFieldTransfers

-- Next-generation near-linear GQA scaling wave (Tracks 44–49):
-- outlier-peeled residual trees, K→V dipole multipoles & streaming binomial decode; split-band NoPE/RoPE & sub-exponential query-span kernels;
-- Gibbs-centered bilinear Whitney FMM & fixed-anchor O(Nd) prefix moments; certified subquadratic branch-and-bound discovery & group-testing separation;
-- Rényi/Shannon entropy phase diagram, causal Haar/Alpert multiwavelets & MTP sibling reuse; outward-quantized INT8 nodes, Eytzinger BFS & tiled GPU rooflines
import MLResearch.GQAOutlierPeelDipoleAndStreamingTree
import MLResearch.GQARoPEBandSplitAndSubExpKernel
import MLResearch.GQACenteredBilinearWhitneyFMM
import MLResearch.GQASubquadraticDiscoveryAndGroupTest
import MLResearch.GQAEntropyPhaseWaveletAndReuse
import MLResearch.GQAWarpCoherentCompactNodesAndRoofline

-- Real-QFN recalibrated bit-exact attention wave (Tracks 50–55, grounded on trained QFN L3/L23/L43 activation profile & llaminar@fc25a11b3):
-- per-pool Q8×K8 exact screening & 16-subset joint 4-head ReLU envelopes; sub-byte K32, closed-loop spherical lag-1 DPCM & split-band cascades;
-- active-row-compacted prefill query-tile KV union & bit-exact micro-tiling; cross-query tiled indexer fusion & independent-batch collapse;
-- B_q×G_12 shared-KV blocking, real-QFN-calibrated main-KV quantization & QSA-2048 mass recall; spherical concentration obstructions & calibrated MI50/XTX/3090 rooflines
import MLResearch.QFNPerPoolExactScreenAndJointReLU
import MLResearch.QFNSubByteDeltaAndBandCascade
import MLResearch.QFNPrefillTileUnionAndCompaction
import MLResearch.QFNTiledIndexerFusionAndCoalescing
import MLResearch.QFNGQASharedKVAndCalibratedCompression
import MLResearch.QFNSphericalObstructionsAndRoofline

-- Real-QFN live-probe recalibration wave (Tracks 56–57):
-- cross-row ambiguity union u = |⋃ Ambig_r| / I, dense sub-tile vs sparse active-row Pareto dominance & GPU (u, a) gates;
-- per-owner static & causal block-64 V-mean centering, exact softmax shift-invariance, calibration-shift bias-variance & FA2Sparse1Row ceilings
import MLResearch.QFNCrossRowAmbiguityAndSubTileSchedule
import MLResearch.QFNValueMeanCenteringAndCompression

-- Post-PR#3 dual-GPU silicon-calibrated long-context QSA & GDN wave (Tracks 58–61):
-- dynamic-cutoff priority refinement, 2^b outward histograms, zero-byte residual tightening, hybrid 4-head exit & L1D+L2 key-stripe cache law;
-- passive L2-locality CTA window scheduling, 32B/64B half-cacheline overfetch, gcd(c, N_ch) channel swizzling & L2-amplified opt-in hybrid KV;
-- deferred-commit prefix-submatrix WY for MTP GDN, 2:1 dual-V shared-K fusion & persistent 192/180 wave-tail / Graham dynamic work queues;
-- multi-layer L2 streaming-bypass (slc) pollution / cold-vs-warm microbenchmark distortion & decay-conditioned hybrid GDN state precision
import MLResearch.QFNIndexerDynamicRefineAndL2Cache
import MLResearch.QFNLongContextL2SchedulingAndAQ8
import MLResearch.GDNDeferredWYAndWaveTailScheduling
import MLResearch.GDNMultiLayerL2BypassAndStatePrecision

-- Full-model 48-layer live-inference numerical anatomy wave (Tracks 62–65, grounded in PR #4 qfn_live_numerical_profile_q4kxl.json):
-- 48L MoE router perturbation-flip cascade vs LMHead, GATED_RMS_NORM x QSA W_O x orthogonal-expert amplification chain & precision-budget allocation;
-- temporal-Jaccard MTP expert-union reuse, heterogeneous CPU+GPU hot-set residency, bit-exact expert-first grouping & {L0, L47} bookend specialization;
-- identity-trunk (M_l = I_4) HC residual dynamics, L1 PLE super-channel seeding & closed-form block-32 Q8_0 vs per-token INT8 SNR separation;
-- tri-modal regime-stratified GDN state SVD geometry, GATED_RMS_NORM truncation obstruction, TP4 vs large-batch crossover & dual-mechanism chunk-WY conditioning
import MLResearch.QFNRouterCascadeAndAmplificationBudget
import MLResearch.QFNMoEHotSetCachingAndBookendSchedule
import MLResearch.QFNIdentityTrunkHCAndSuperChannelQuant
import MLResearch.QFNRegimeStratifiedGDNStateAndStationarity

-- Post-PR#5 out-of-sample & dual-GPU rescue wave (Tracks 66–69, grounded in qfn_batch20_outofsample_validation.json):
-- online non-stationary ExpertOverlay caching (2-Hit EWMA-LFU + prefill-primed shadow) under cross-domain shifts & rc=1 tails;
-- exact relative directional GATED_RMS_NORM Jacobian, super-unit interior QSA W_O stretch, lossless BF16->FP16 X32xW16 router & FP16/FP32 PeerPush;
-- signed-key chunk-WY constructive compounding, fast-head Neumann obstruction, 3-level block-triangular stability & CUDA TF32 vs FP32 propagation;
-- batched Dense FP16 vs Adaptive FP16/FP32 vs BF16 vs Brand-SVD GDN state dominance under dynamic per-token lambda excursions
import MLResearch.QFNOnlineExpertOverlayCachingAndShift
import MLResearch.QFNInteriorWOPrecisionAndRouterParity
import MLResearch.QFNSignedKeyChunkWYAndTF32Stability
import MLResearch.QFNBatchedFP16GDNStateDominance

-- Startup weight- and activation-precomputation wave (Tracks 70–73, grounded in qfn_live_numerical_profile_q4kxl.json & qfn_batch20_outofsample_validation.json):
-- certified sub-byte LMHead shadow screening (Q4_0/Q3/Q2 + outward ||e_i||_2 + hot-channel split) & SVD-only obstruction;
-- exact GDN/HC static gain absorption, SmoothQuant + global sorted-K32 permutation optimality & interior QSA W_O cancellation floor;
-- startup GDN [FP16 | FP32] physical head layout & 3:1 triple-promotion tax, multi-domain ExpertOverlay warm seeding & symmetric TP4 K32 repacking;
-- exact Layer-0 4x HC collapse, bit-exact Tier-1/2 frequent-token prefix caches, Layer-1 PLE causal boundary & uniform Amdahl ceiling
import MLResearch.QFNStartupLMHeadCertifiedShadowScreen
import MLResearch.QFNStartupGainFoldAndMonomialPrecond
import MLResearch.QFNStartupGDNLayoutAndRouterSeeding
import MLResearch.QFNStartupLayer0CollapseAndVocabCache

-- Strict 0-ULP decode QSA indexer wave (Tracks 74–76, grounded in qfn_empirical_activation_profile.json & Audit §7–§8):
-- step-(n-1) threshold-seeded single-pass streaming decode indexer (prev_top1024, M=1/8/16 & fail-closed overflow);
-- pool-sharded TP4/TP2 distributed 0-ULP decode indexer (strided p % P == r, 8 MiB L2 extension to 986,880 tok & PeerPush crossovers);
-- zero-query-error (FP32 / 2-slice Q8) + joint 16-subset ReLU decode screening (0 B extra key storage) & formal K6 refutation
import MLResearch.QFNDecodeSeededSinglePassIndexer
import MLResearch.QFNDecodePoolShardedTPIndexer
import MLResearch.QFNDecodeZeroQueryErrorIndexer

-- Strict 0-ULP decode MTP draft-loop, verifier LMHead & PeerPush overlap wave (Tracks 77–79, grounded in qfn_live_numerical_profile_q4kxl.json & Audit §7–§8):
-- 0-ULP-target MTP draft-loop diet (LMHead shortlist/compression, blk.48 quant & top-k' pruning, suffix-automaton hybrid drafting);
-- draft-incumbent-seeded & accept-prefix early-stop 0-ULP verifier LMHead screening (MTP f7/f15 extension of Track 70);
-- batched-width 0-ULP draft trees, exact Dinkelbach/Bellman optimal draft stopping (dyn15) & 2-stripe output-channel PeerPush overlap
import MLResearch.QFNZeroULPMTPDraftDietAndSuffix
import MLResearch.QFNZeroULPVerifierLMHeadEarlyStop
import MLResearch.QFNZeroULPBatchTreeBellmanAndStripeOverlap

-- Strict 0-ULP decode frontier wave anchored in qfn-megakernels@64d4245054 & 2025-2026 literature (Tracks 80–83):
-- epilogue/prologue fused PeerPush across 96 TP boundaries & 1-sync optimistic LMHead shadow (FlashDMoE / FLUX / TileLink / Comet);
-- SSD/Saguaro async multi-outcome drafting, PP zero-bubble speculation (SPD / PipeSpec), EVICT MoE truncation & free bucket-slack trees (Token Recycling / SuffixDecoding);
-- TieredOverlay cross-layer speculative expert prefetching vs Fiddler activation shipping & PCIe contention guard (ProMoE / Fiddler / DuoServe-MoE / MoE-SpeQ);
-- hardware-aware lossless weight entropy decoding (ZipServ TCA-TBE / DFloat11 / high-crest Q8_0 bit-plane) & sm_86 vs gfx906 ALU-hiding rooflines
import MLResearch.QFNZeroULPFusedPeerPushAndSingleSyncShadow
import MLResearch.QFNZeroULPAsyncSSDPipeAndEVICT
import MLResearch.QFNZeroULPTieredOverlayPrefetchVsFiddler
import MLResearch.QFNZeroULPLosslessEntropyWeightDecode

-- Automatic orchestration planner & topology cost-model formalization wave anchored in qfn-megakernels@ff587b6073 (Tracks 84–88):
-- full rooted PCIe bridge-tree multi-commodity cut & collective crossing bounds (equal-speed shared uplinks, dual-switch bisection, mixed-vendor host staging);
-- heterogeneous K-stage PP optimal partitioning (serial decode + pipelinedPrefillSeconds), full-duplex D2H||H2D striping & shared NUMA DDR contention;
-- skew-calibrated MoE ExpertOverlay hit-rate / strategy-inversion bounds, LPT apportioned barriers & MTP acceptance-adjusted decode cost;
-- noise-robust permutation-invariant frontier selection (F_delta / F_int), intransitivity of naive pairwise eps-tie-breaks & multi-workload Pareto pruning;
-- 3-regime P2P-aware multi-switch routing (intra-switch P2P vs bottlenecked cross-switch P2P vs ACS/non-P2P host-bounce detour & 1-hop intra-switch relays)
import MLResearch.PlannerPCIeFabricCutModel
import MLResearch.PlannerHeterogeneousTopologyAndContention
import MLResearch.PlannerSkewedOverlayAndMTPCost
import MLResearch.PlannerNoiseRobustSelectionAndDominance
import MLResearch.PlannerP2PAccessAndSwitchRouting

-- OpenAI Dec 11, 2026 math-to-QFN kernel transfer wave (Tracks 89–91):
-- ERH §19 Lemma a:factor cumulative log-decay potential 16×16 tile skipping & 1-step Atkinson/Schur bounds for QFN C=64 chunk-WY prefill;
-- Arithmetic-tensor two-error centered-modulo + sparse INT4 quotient GEMV (Y = Z + 2^q G + E) on QFN superchannels without FP16 outlier weight columns;
-- Adelic §E.3b/§E.8 (Paeth/Hao-Shi) bijective 3-shear integer-lifting RoPE & Smith guard-bit bounds for zero-drift relocatable quantized KV caches
import MLResearch.QFNDecayPotentialChunkWYTileSkip
import MLResearch.QFNModuloSparseQuotientINT4GEMV
import MLResearch.QFNBijectiveLiftingRoPEQuantKV
