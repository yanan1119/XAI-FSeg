"""
GPDA wrapper models.

Each wrapper integrates Gradient-Prior Distilled Attention (GPDA),
Causal-Constrained Attention Reweighting (CCAR), and Multi-Scale
Attention Pyramid (MSAP) into a base segmentation backbone.

All wrappers return a unified dict from forward():
    {
        'pred':              segmentation logits  [B, n_classes, H, W],
        'attention':         final attention map   [B, H, W],
        'multi_scale_attns': list of per-scale attention maps,
        'align_loss':        scalar GPDA alignment loss,
        'edge_loss':         scalar (populated externally via compute_edge_loss),
    }
"""
