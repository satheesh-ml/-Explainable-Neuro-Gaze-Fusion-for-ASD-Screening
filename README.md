# -Explainable-Neuro-Gaze-Fusion-for-ASD-Screening


Dataset: (1) ABIDE I+II as above; (2) Saliency4ASD – eye-movement fixation maps/scanpaths, 300 images, 14 ASD + 14 control children: https://zenodo.org/record/2647418
Workflow: MRI + gaze heatmaps → harmonization + enhancement → hybrid feature selection → hybrid feature extraction per modality → cross-attention fusion → hybrid-optimizer tuning → MoE classifier → XAI → cross-dataset + ablation + statistical tests.
Phase	Model(s)	Novel name
Image enhancement	DiffIR (MRI); Gaussian-refined fixation maps (gaze)	–
Feature selection (hybrid 2)	TabPFN v2 importance + Top-k Sparse Autoencoder	PFN-SAE Selector (PSS)
Feature extraction (hybrid 3)	MaxViT + Hiera + Vision-LSTM	HiMaX-ViL
Optimization (hybrid 2)	Hippopotamus Optimization + Polar Lights Optimizer	HiPoLa Optimizer
Fusion (added)	Perceiver IO cross-attention	–
Classifier + domain shift (added)	Mixture-of-Experts head + Deep CORAL	–
XAI (added)	Grad-CAM++ + SHAP	–
