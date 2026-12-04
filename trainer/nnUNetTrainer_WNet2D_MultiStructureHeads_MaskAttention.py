import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
import functools
from torch.distributions.uniform import Uniform
import numpy as np
from timm.models.layers import DropPath, trunc_normal_


BNNorm2d = nn.BatchNorm2d
LNNorm = nn.LayerNorm
Activation = nn.GELU

class up_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(up_conv, self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=False),
            BNNorm2d(ch_out),
            Activation()
        )

    def forward(self, x):
        x = self.up(x)
        return x

class down_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(down_conv, self).__init__()
        self.down = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=2, padding=1, bias=False),
            BNNorm2d(ch_out),
            Activation()
        )

    def forward(self, x):
        x = self.down(x)
        return x

class MOSAFBlock(nn.Module):
    """
    Multi-Structure Shared Attention Fusion (MOSAF) block.
    Uses parallel dilated convolutions and channel fusion to provide multi-scale local context.
    """
    def __init__(self, inplanes, planes, dilation_rates=(1, 3)):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(inplanes, planes, kernel_size=3, padding=rate, dilation=rate, bias=False),
                    BNNorm2d(planes),
                    Activation(),
                )
                for rate in dilation_rates
            ]
        )
        fused_channels = planes * len(dilation_rates)
        self.fuse = nn.Sequential(
            nn.Conv2d(fused_channels, planes, kernel_size=1, stride=1, padding=0, bias=False),
            BNNorm2d(planes),
            Activation(),
        )

    def forward(self, x):
        multi_scale = [branch(x) for branch in self.branches]
        x = torch.cat(multi_scale, dim=1)
        return self.fuse(x)

class MaskAttention(nn.Module):
    """
    Mask-guided attention module for refining structure-specific predictions.
    Can be used with coarse masks from previous epoch/stage.
    """
    def __init__(self, in_channels):
        super(MaskAttention, self).__init__()
        self.attention_conv = nn.Sequential(
            nn.Conv2d(in_channels + 1, in_channels, kernel_size=1, bias=False),
            BNNorm2d(in_channels),
            nn.Sigmoid()
        )
    
    def forward(self, x, mask=None):
        """
        Args:
            x: feature map [B, C, H, W]
            mask: optional coarse mask [B, 1, H, W], if None, skip attention
        """
        if mask is not None:
            # Resize mask to match feature size
            if mask.shape[-2:] != x.shape[-2:]:
                mask = F.interpolate(mask, size=x.shape[-2:], mode='bilinear', align_corners=False)
            # Concatenate and compute attention
            combined = torch.cat([x, mask], dim=1)
            attention = self.attention_conv(combined)
            x = x * attention
        return x

class StructureSpecificHead(nn.Module):
    """
    Lightweight structure-specific head with MOSAF + optional mask attention.
    Each head only has 2-3 layers to keep it lightweight.
    
    Supports two modes:
    1. forward_without_attention: Generate coarse prediction (no mask attention)
    2. forward: Generate refined prediction using mask from coarse prediction
    """
    def __init__(self, in_channels, mid_channels=None, use_mask_attention=True):
        super(StructureSpecificHead, self).__init__()
        if mid_channels is None:
            mid_channels = in_channels // 2
        
        self.use_mask_attention = use_mask_attention
        self.mid_channels = mid_channels
        
        # Layer 1: MOSAF for multi-scale local feature extraction
        self.mosaf = MOSAFBlock(in_channels, mid_channels, dilation_rates=(1, 3))
        
        # Layer 2: Optional mask attention
        if use_mask_attention:
            self.mask_attn = MaskAttention(mid_channels)
        
        # Layer 3: Final conv to output single channel
        self.final_conv = nn.Conv2d(mid_channels, 1, kernel_size=1, stride=1, padding=0)
    
    def forward_without_attention(self, x):
        """
        Forward pass without mask attention - used to generate coarse prediction.
        
        Args:
            x: shared features from WNet decoder [B, C, H, W]
        Returns:
            coarse output [B, 1, H, W]
        """
        feat = self.mosaf(x)
        return self.final_conv(feat)
    
    def forward_with_attention(self, x, mask):
        """
        Forward pass with mask attention - used to generate refined prediction.
        
        Args:
            x: shared features from WNet decoder [B, C, H, W]
            mask: coarse mask for this structure [B, 1, H, W]
        Returns:
            refined output [B, 1, H, W]
        """
        feat = self.mosaf(x)
        if self.use_mask_attention and mask is not None:
            feat = self.mask_attn(feat, mask)
        return self.final_conv(feat)
    
    def forward(self, x, mask=None):
        """
        Default forward - backward compatible.
        
        Args:
            x: shared features from WNet decoder [B, C, H, W]
            mask: optional coarse mask for this structure [B, 1, H, W]
        """
        feat = self.mosaf(x)
        
        if self.use_mask_attention and mask is not None:
            feat = self.mask_attn(feat, mask)
        
        return self.final_conv(feat)

class OPE(nn.Module):
    def __init__(self, inplanes, planes):
        super(OPE, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, inplanes, 3, stride=1, padding=1)
        self.bn1 = BNNorm2d(inplanes)
        self.act = Activation()
        self.down = down_conv(inplanes, planes)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.down(out)

        return out

class local_block(nn.Module):
    def __init__(self, inplanes, hidden_planes, planes, groups=1, down_or_up=None, dilation_rates=(1, 3)):
        super(local_block, self).__init__()
        core = MOSAFBlock(inplanes=inplanes, planes=hidden_planes, dilation_rates=dilation_rates)
        blocks = [core]

        if down_or_up is None:
            if hidden_planes != planes:
                raise ValueError("hidden_planes must equal planes when down_or_up is None")
        elif down_or_up == 'down':
            blocks.append(down_conv(hidden_planes, planes))
        elif down_or_up == 'up':
            blocks.append(up_conv(hidden_planes, planes))
        else:
            raise ValueError(f"Unsupported down_or_up option: {down_or_up}")

        self.BasicBlock = nn.Sequential(*blocks)

    def forward(self, x):
        return self.BasicBlock(x)


class Pooling(nn.Module):
    def __init__(self, pool_size=3):
        super().__init__()
        self.pool = nn.AvgPool2d(pool_size, stride=1, padding=pool_size//2, count_include_pad=False)

    def forward(self, x):
        return self.pool(x) - x

class GroupNorm(nn.GroupNorm):
    def __init__(self, num_channels, **kwargs):
        super().__init__(1, num_channels, **kwargs)

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, drop=0.):
        super().__init__()

        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.act = Activation()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class global_block(nn.Module):
    def __init__(self, in_dim, dim, num_heads, pool_size=3, mlp_ratio=4., drop=0., drop_path=0., sr_ratio=1):
        super().__init__()

        self.in_dim = in_dim
        self.dim = dim

        self.proj = nn.Conv2d(in_dim, dim, kernel_size=3,  padding=1)
        self.norm1 = GroupNorm(dim)
        self.attn = Pooling(pool_size=pool_size)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = GroupNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, out_features=dim, drop=drop)

    def forward(self, x):
        x = self.proj(x)
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class WNet2D_MultiStructureHeads(nn.Module):
    """
    WNet2D with shared encoder-decoder + lightweight multi-structure heads.
    
    Architecture:
    - Shared WNet encoder-decoder produces high-resolution feature map G_shared
    - K structure-specific heads (each 2-3 layers) process G_shared independently
    - Each head outputs single-channel probability map for one structure
    
    This design:
    - Reduces parameters compared to full multi-decoder approach
    - Maintains structure-specific modeling capability
    - Suitable for multi-structure segmentation with limited GPU memory
    """
    def __init__(self, in_channel, num_classes, deep_supervised, 
                 layer_channel=[16, 32, 64, 128, 256], 
                 global_dim=[8, 16, 32, 64, 128], 
                 num_heads=[1, 2, 4, 8], 
                 sr_ratio=[8, 4, 2, 1],
                 use_mask_attention=True,
                 head_mid_channels=None):
        """
        Args:
            in_channel: input channels
            num_classes: number of structures (K + 1 including background)
            deep_supervised: whether to use deep supervision
            layer_channel: channels for local branches
            global_dim: channels for global branches
            num_heads: attention heads for global blocks
            sr_ratio: spatial reduction ratios
            use_mask_attention: whether to use mask attention in heads
            head_mid_channels: middle channels for structure heads, default is layer_channel[0]//2
        """
        super(WNet2D_MultiStructureHeads, self).__init__()

        self.deep_supervised = deep_supervised
        self.num_classes = num_classes
        self.use_mask_attention = use_mask_attention
        
        if head_mid_channels is None:
            head_mid_channels = layer_channel[0] // 2

        # ============ Shared WNet Encoder-Decoder ============
        
        self.input_l0 = nn.Sequential(
            nn.Conv2d(in_channel, layer_channel[0], kernel_size=3, stride=1, padding=1),
            BNNorm2d(layer_channel[0]),
            Activation(),
            nn.Conv2d(layer_channel[0], layer_channel[0], kernel_size=3, stride=1, padding=1),
            BNNorm2d(layer_channel[0]),
            Activation()
        )

        # Encoder 1
        self.encoder1_l1_local = OPE(layer_channel[0], layer_channel[1])
        self.encoder1_l1_global = global_block(layer_channel[0], global_dim[0], num_heads=num_heads[0], sr_ratio=sr_ratio[0])

        self.encoder1_l2_local = OPE(layer_channel[1], layer_channel[2])
        self.encoder1_l2_global = global_block(layer_channel[1], global_dim[1], num_heads=num_heads[1], sr_ratio=sr_ratio[1])

        self.encoder1_l3_local = OPE(layer_channel[2], layer_channel[3])
        self.encoder1_l3_global = global_block(layer_channel[2], global_dim[2], num_heads=num_heads[2], sr_ratio=sr_ratio[2])

        self.encoder1_l4_local = OPE(layer_channel[3], layer_channel[4])
        self.encoder1_l4_global = global_block(layer_channel[3], global_dim[3], num_heads=num_heads[3], sr_ratio=sr_ratio[3])

        # Decoder 1
        self.decoder1_l4_local = local_block(layer_channel[4], layer_channel[4], layer_channel[3], down_or_up='up')
        self.decoder1_l4_global = global_block(layer_channel[4], global_dim[4], num_heads=num_heads[3], sr_ratio=sr_ratio[3])

        self.decoder1_l3_local = local_block(layer_channel[3] + global_dim[3], layer_channel[3], layer_channel[2], down_or_up='up')
        self.decoder1_l3_global = global_block(layer_channel[3] + global_dim[3], global_dim[3], num_heads=num_heads[2], sr_ratio=sr_ratio[2])

        self.decoder1_l2_local = local_block(layer_channel[2] + global_dim[2], layer_channel[2], layer_channel[1], down_or_up='up')
        self.decoder1_l2_global = global_block(layer_channel[2] + global_dim[2], global_dim[2], num_heads=num_heads[1], sr_ratio=sr_ratio[1])

        self.decoder1_l1_local = local_block(layer_channel[1] + global_dim[1], layer_channel[1], layer_channel[0], down_or_up='up')
        self.decoder1_l1_global = global_block(layer_channel[1] + global_dim[1], global_dim[1], num_heads=num_heads[0], sr_ratio=sr_ratio[0])

        # Encoder 2
        self.encoder2_l1_local = local_block(layer_channel[0] + global_dim[0], layer_channel[0], layer_channel[1], down_or_up='down')
        self.encoder2_l1_global = global_block(layer_channel[0] + global_dim[0], global_dim[0], num_heads=num_heads[0], sr_ratio=sr_ratio[0])

        self.encoder2_l2_local = local_block(layer_channel[1] + global_dim[1], layer_channel[1], layer_channel[2], down_or_up='down')
        self.encoder2_l2_global = global_block(layer_channel[1] + global_dim[1], global_dim[1], num_heads=num_heads[1], sr_ratio=sr_ratio[1])

        self.encoder2_l3_local = local_block(layer_channel[2] + global_dim[2], layer_channel[2], layer_channel[3], down_or_up='down')
        self.encoder2_l3_global = global_block(layer_channel[2] + global_dim[2], global_dim[2], num_heads=num_heads[2], sr_ratio=sr_ratio[2])

        self.encoder2_l4_local = local_block(layer_channel[3] + global_dim[3], layer_channel[3], layer_channel[4], down_or_up='down')
        self.encoder2_l4_global = global_block(layer_channel[3] + global_dim[3], global_dim[3], num_heads=num_heads[3], sr_ratio=sr_ratio[3])

        # Decoder 2 (shared part)
        self.decoder2_l4_local = local_block(layer_channel[4] + global_dim[4], layer_channel[4], layer_channel[3], down_or_up='up')
        self.decoder2_l3_local = local_block(layer_channel[3] + global_dim[3], layer_channel[3], layer_channel[2], down_or_up='up')
        self.decoder2_l2_local = local_block(layer_channel[2] + global_dim[2], layer_channel[2], layer_channel[1], down_or_up='up')
        self.decoder2_l1_local = local_block(layer_channel[1] + global_dim[1], layer_channel[1], layer_channel[0], down_or_up='up')
        
        # Final shared feature processing
        self.shared_feature_process = local_block(layer_channel[0] + global_dim[0], layer_channel[0], layer_channel[0], down_or_up=None)

        # ============ Multi-Structure Heads ============
        # Create background head (no mask attention for background)
        self.background_head = StructureSpecificHead(
            in_channels=layer_channel[0],
            mid_channels=head_mid_channels,
            use_mask_attention=False  # Background doesn't need mask attention
        )
        
        # Create K-1 structure-specific heads (foreground structures)
        self.structure_heads = nn.ModuleList([
            StructureSpecificHead(
                in_channels=layer_channel[0],
                mid_channels=head_mid_channels,
                use_mask_attention=use_mask_attention
            )
            for _ in range(num_classes - 1)  # K-1 foreground structures
        ])
        
        # For deep supervision, create heads at intermediate resolutions
        if self.deep_supervised:
            # Deep supervision background heads
            self.ds_bg_head_l1 = StructureSpecificHead(layer_channel[1], head_mid_channels, use_mask_attention=False)
            self.ds_bg_head_l2 = StructureSpecificHead(layer_channel[2], head_mid_channels, use_mask_attention=False)
            self.ds_bg_head_l3 = StructureSpecificHead(layer_channel[3], head_mid_channels, use_mask_attention=False)
            
            # Deep supervision at level 1 (half resolution)
            self.ds_heads_l1 = nn.ModuleList([
                StructureSpecificHead(layer_channel[1], head_mid_channels, use_mask_attention=False)
                for _ in range(num_classes - 1)
            ])
            # Deep supervision at level 2 (quarter resolution)
            self.ds_heads_l2 = nn.ModuleList([
                StructureSpecificHead(layer_channel[2], head_mid_channels, use_mask_attention=False)
                for _ in range(num_classes - 1)
            ])
            # Deep supervision at level 3
            self.ds_heads_l3 = nn.ModuleList([
                StructureSpecificHead(layer_channel[3], head_mid_channels, use_mask_attention=False)
                for _ in range(num_classes - 1)
            ])

    def forward(self, x):
        """
        Forward pass with internal coarse-to-fine refinement.
        
        The mask attention is now computed WITHIN the same forward pass:
        1. First generate coarse predictions without mask attention
        2. Use coarse predictions as masks to refine the final output
        
        Args:
            x: input image [B, C, H, W]
        
        Returns:
            if deep_supervised: list of [output_final, output_ds1, output_ds2, output_ds3]
                               each output is [B, num_classes, H, W] (includes background)
            else: output_final [B, num_classes, H, W]
        """
        # ============ Shared WNet Forward Pass ============
        
        # Encoder-decoder 1
        x_e1_l0 = self.input_l0(x)

        x_e1_l1_local = self.encoder1_l1_local(x_e1_l0)
        x_e1_l0_global = self.encoder1_l1_global(x_e1_l0)

        x_e1_l2_local = self.encoder1_l2_local(x_e1_l1_local)
        x_e1_l1_global = self.encoder1_l2_global(x_e1_l1_local)

        x_e1_l3_local = self.encoder1_l3_local(x_e1_l2_local)
        x_e1_l2_global = self.encoder1_l3_global(x_e1_l2_local)

        x_e1_l4_local = self.encoder1_l4_local(x_e1_l3_local)
        x_e1_l3_global = self.encoder1_l4_global(x_e1_l3_local)

        x_d1_l3_local = self.decoder1_l4_local(x_e1_l4_local)
        x_d1_l4_global = self.decoder1_l4_global(x_e1_l4_local)

        x_d1_l3 = torch.cat((x_d1_l3_local, x_e1_l3_global), dim=1)
        x_d1_l2_local = self.decoder1_l3_local(x_d1_l3)
        x_d1_l3_global = self.decoder1_l3_global(x_d1_l3)

        x_d1_l2 = torch.cat((x_d1_l2_local, x_e1_l2_global), dim=1)
        x_d1_l1_local = self.decoder1_l2_local(x_d1_l2)
        x_d1_l2_global = self.decoder1_l2_global(x_d1_l2)

        x_d1_l1 = torch.cat((x_d1_l1_local, x_e1_l1_global), dim=1)
        x_d1_l0_local = self.decoder1_l1_local(x_d1_l1)
        x_d1_l1_global = self.decoder1_l1_global(x_d1_l1)

        # Encoder-decoder 2
        x_e2_l0 = torch.cat((x_d1_l0_local, x_e1_l0_global), dim=1)
        x_e2_l1_local = self.encoder2_l1_local(x_e2_l0)
        x_e2_l0_global = self.encoder2_l1_global(x_e2_l0)

        x_e2_l1 = torch.cat((x_e2_l1_local, x_d1_l1_global), dim=1)
        x_e2_l2_local = self.encoder2_l2_local(x_e2_l1)
        x_e2_l1_global = self.encoder2_l2_global(x_e2_l1)

        x_e2_l2 = torch.cat((x_e2_l2_local, x_d1_l2_global), dim=1)
        x_e2_l3_local = self.encoder2_l3_local(x_e2_l2)
        x_e2_l2_global = self.encoder2_l3_global(x_e2_l2)

        x_e2_l3 = torch.cat((x_e2_l3_local, x_d1_l3_global), dim=1)
        x_e2_l4_local = self.encoder2_l4_local(x_e2_l3)
        x_e2_l3_global = self.encoder2_l4_global(x_e2_l3)

        # Decoder 2
        x_e2_l4 = torch.cat((x_e2_l4_local, x_d1_l4_global), dim=1)
        x_d2_l3_local = self.decoder2_l4_local(x_e2_l4)

        x_d2_l3 = torch.cat((x_d2_l3_local, x_e2_l3_global), dim=1)
        x_d2_l2_local = self.decoder2_l3_local(x_d2_l3)

        x_d2_l2 = torch.cat((x_d2_l2_local, x_e2_l2_global), dim=1)
        x_d2_l1_local = self.decoder2_l2_local(x_d2_l2)

        x_d2_l1 = torch.cat((x_d2_l1_local, x_e2_l1_global), dim=1)
        x_d2_l0_local = self.decoder2_l1_local(x_d2_l1)

        x_d2_l0 = torch.cat((x_d2_l0_local, x_e2_l0_global), dim=1)
        G_shared = self.shared_feature_process(x_d2_l0)  # [B, C, H, W]

        # ============ Multi-Structure Heads ============
        
        outputs = []
        
        if self.deep_supervised:
            # Deep supervision outputs at different resolutions (no mask attention)
            # Level 3 (lowest resolution)
            ds3_bg = self.ds_bg_head_l3(x_d2_l3_local, None)
            ds3_outputs = [ds3_bg]
            for head in self.ds_heads_l3:
                ds3_outputs.append(head(x_d2_l3_local, None))
            ds3_output = torch.cat(ds3_outputs, dim=1)  # [B, num_classes, H/8, W/8]
            outputs.append(ds3_output)
            
            # Level 2
            ds2_bg = self.ds_bg_head_l2(x_d2_l2_local, None)
            ds2_outputs = [ds2_bg]
            for head in self.ds_heads_l2:
                ds2_outputs.append(head(x_d2_l2_local, None))
            ds2_output = torch.cat(ds2_outputs, dim=1)  # [B, num_classes, H/4, W/4]
            outputs.append(ds2_output)
            
            # Level 1
            ds1_bg = self.ds_bg_head_l1(x_d2_l1_local, None)
            ds1_outputs = [ds1_bg]
            for head in self.ds_heads_l1:
                ds1_outputs.append(head(x_d2_l1_local, None))
            ds1_output = torch.cat(ds1_outputs, dim=1)  # [B, num_classes, H/2, W/2]
            outputs.append(ds1_output)
        
        # ============ Final Output with Internal Coarse-to-Fine Refinement ============
        
        # Step 1: Generate coarse predictions (without mask attention)
        coarse_bg = self.background_head.forward_without_attention(G_shared)
        coarse_fg_outputs = []
        for head in self.structure_heads:
            coarse_fg_outputs.append(head.forward_without_attention(G_shared))
        
        # Combine coarse predictions: [B, num_classes, H, W]
        coarse_output = torch.cat([coarse_bg] + coarse_fg_outputs, dim=1)
        
        # Step 2: Generate refined predictions using coarse masks (if mask attention enabled)
        if self.use_mask_attention:
            # Convert coarse logits to probability masks
            # Note: We don't detach() here to allow gradients to flow back and improve coarse mask quality
            coarse_probs = torch.softmax(coarse_output, dim=1)
            
            # Background doesn't use mask attention, just use coarse output
            final_bg = coarse_bg
            
            # Refine foreground structures using their respective coarse masks
            refined_fg_outputs = []
            for i, head in enumerate(self.structure_heads):
                # Get coarse mask for this structure (channel i+1, since 0 is background)
                structure_mask = coarse_probs[:, i+1:i+2, :, :]  # [B, 1, H, W]
                refined_output = head.forward_with_attention(G_shared, structure_mask)
                refined_fg_outputs.append(refined_output)
            
            final_output = torch.cat([final_bg] + refined_fg_outputs, dim=1)  # [B, num_classes, H, W]
        else:
            # No mask attention, use coarse output directly
            final_output = coarse_output
        
        # If mask attention is enabled, add coarse_output BEFORE final_output
        # so that after reversal, final_output will be at outputs[0]
        if self.use_mask_attention:
            outputs.append(coarse_output)  # Auxiliary supervision for coarse output
        
        # Add final_output LAST (before reversal)
        # This ensures final_output becomes outputs[0] after reversal
        outputs.append(final_output)
        
        # Reverse order for consistency with nnUNet (finest to coarsest)
        # Before reversal: [ds3, ds2, ds1, coarse(optional), final]
        # After reversal:  [final, coarse(optional), ds1, ds2, ds3]
        outputs = outputs[::-1]
        
        if self.deep_supervised:
            return outputs
        else:
            return outputs[0]


from torch._dynamo import OptimizedModule
from torch.amp import autocast
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import dummy_context


class nnUNetTrainer_WNet2D_MultiStructureHeads_MaskAttention(nnUNetTrainer):
    """
    nnUNet Trainer for WNet2D with Multi-Structure Heads (Scheme 5).
    
    Features:
    - Shared WNet encoder-decoder for efficient feature extraction
    - Lightweight structure-specific heads for multi-structure segmentation
    - Mask-guided attention for refinement (enabled from epoch 0)
    - No coarse-to-fine warm-up schedule
    """
    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        # Set batch_dice before calling super().__init__()
        if 'batch_dice' not in plans['configurations'][configuration]:
            plans['configurations'][configuration]['batch_dice'] = False
        # Override batch size to 16 for this training
        plans['configurations'][configuration]['batch_size'] = 16
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.enable_deep_supervision = True
        self.initial_lr = 1e-3  # 固定学习率0.001
        self.num_epochs = 500  # 用户指定500 epoch

        # Mask attention will be enabled after network initialization
        self.use_mask_attention = False

        # 强制覆盖学习率（确保不使用调度器衰减）
        self.initial_lr = 0.001

        # 调试打印 - 确认代码被加载
        print(f"\n!!! 调试信息：加载了v1.5训练器 (MaskAttention) !!!")
        print(f"initial_lr设置为: {self.initial_lr}")
        print(f"num_epochs设置为: {self.num_epochs}")
        print(f"Mask attention 将在初始化后启用\n")

    def initialize(self):
        """Override to enable mask attention after network initialization."""
        super().initialize()
        # Enable mask attention after network is built
        if self.is_ddp:
            mod = self.network.module
        else:
            mod = self.network
        mod.use_mask_attention = True
        self.use_mask_attention = True
        self.loss = self._build_loss(include_coarse_supervision=True)
        self.print_to_log_file("Mask attention enabled")
    
    def load_checkpoint(self, filename_or_checkpoint) -> None:
        """
        Override to synchronize mask attention state after checkpoint load.
        The network's use_mask_attention is saved in state_dict, but the trainer's
        self.use_mask_attention is not saved. We need to sync them and rebuild the loss.
        """
        super().load_checkpoint(filename_or_checkpoint)

        # Get the network's use_mask_attention state
        if self.is_ddp:
            mod = self.network.module
        else:
            mod = self.network
        if isinstance(mod, OptimizedModule):
            mod = mod._orig_mod

        network_mask_attention = getattr(mod, 'use_mask_attention', False)

        # Sync trainer's state with network's state
        if network_mask_attention != self.use_mask_attention:
            self.use_mask_attention = network_mask_attention
            # Rebuild loss to match the current state
            self.loss = self._build_loss(include_coarse_supervision=network_mask_attention)
            status = "enabled" if network_mask_attention else "disabled"
            self.print_to_log_file(f"Checkpoint loaded: Mask attention {status}, loss function rebuilt")

    def configure_optimizers(self):
        """
        Configure optimizer with fixed learning rate (no decay).
        Override to return only optimizer without any scheduler.
        """
        optimizer = torch.optim.SGD(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,
                                    momentum=0.99, nesterov=True)
        # 返回None作为scheduler，这样就不会有学习率衰减
        return optimizer, None

    def on_train_epoch_start(self):
        """
        Override to skip lr_scheduler.step() - keep learning rate constant at 0.001.
        """
        self.network.train()
        # 跳过self.lr_scheduler.step()调用，保持学习率不变
        self.print_to_log_file('')
        self.print_to_log_file(f'Epoch {self.current_epoch}')
        self.print_to_log_file(
            f"Current learning rate: {np.round(self.optimizer.param_groups[0]['lr'], decimals=5)}")
        # lrs are the same for all workers so we don't need to gather them in case of DDP training
        self.logger.log('lrs', self.optimizer.param_groups[0]['lr'], self.current_epoch)


    def _build_loss(self, include_coarse_supervision=False):
        """
        Build loss function with optional coarse output supervision.
        
        Args:
            include_coarse_supervision: If True, adds an extra weight for coarse_output
                                        auxiliary supervision (used when mask attention is enabled)
        
        Output order after reversal in forward():
        - Without coarse supervision: [final, ds1, ds2, ds3]
        - With coarse supervision:    [final, coarse, ds1, ds2, ds3]
        
        Weights are designed to match this exact order.
        """
        from nnunetv2.training.loss.dice import get_tp_fp_fn_tn, MemoryEfficientSoftDiceLoss
        from nnunetv2.training.loss.robust_ce_loss import RobustCrossEntropyLoss
        from nnunetv2.utilities.helpers import softmax_helper_dim1
        from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
        from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
        
        loss = DC_and_CE_loss({'batch_dice': False,
                               'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp}, {}, 
                              weight_ce=1, weight_dice=1,
                              ignore_label=self.label_manager.ignore_label, dice_class=MemoryEfficientSoftDiceLoss)
        
        # wrap the loss for deep supervision
        if self.enable_deep_supervision:
            # Manually define weights to ensure correct matching with output order
            # Output order: [final, coarse(optional), ds1, ds2, ds3]
            # 
            # Weight strategy:
            # - final: 1.0 (highest weight, this is the main output)
            # - coarse: 0.5 (auxiliary supervision when mask attention is enabled)
            # - ds1 (H/2): 0.5
            # - ds2 (H/4): 0.25
            # - ds3 (H/8): 0 (lowest resolution, ignored)
            
            if include_coarse_supervision:
                # With coarse supervision: [final, coarse, ds1, ds2, ds3]
                weights = [1.0, 0.5, 0.5, 0.25, 0.0]
            else:
                # Without coarse supervision: [final, ds1, ds2, ds3]
                weights = [1.0, 0.5, 0.25, 0.0]
            
            # Normalize weights
            total = sum(weights)
            weights = [w / total for w in weights]
            
            loss = DeepSupervisionWrapper(loss, weights)
        
        return loss

    def set_deep_supervision_enabled(self, enabled: bool):
        """
        This function is specific for the default architecture in nnU-Net. If you change the architecture, there are
        chances you need to change this as well!
        """
        if self.is_ddp:
            mod = self.network.module
        else:
            mod = self.network
        if isinstance(mod, OptimizedModule):
            mod = mod._orig_mod
        mod.deep_supervised = enabled

    @staticmethod
    def build_network_architecture(architecture_class_name,
                                   arch_init_kwargs,
                                   arch_init_kwargs_req_import,
                                   num_input_channels,
                                   num_output_channels,
                                   enable_deep_supervision):
        from dynamic_network_architectures.initialization.weight_init import InitWeights_He
        
        model = WNet2D_MultiStructureHeads(
            in_channel=num_input_channels, 
            num_classes=num_output_channels, 
            deep_supervised=enable_deep_supervision,
            use_mask_attention=True
        )
        model.apply(InitWeights_He(1e-2))
        return model
    
    def set_mask_attention_enabled(self, enabled: bool):
        """
        Enable or disable mask attention in the network.
        When enabled, the network performs internal coarse-to-fine refinement
        within each forward pass.
        
        Also rebuilds the loss function to account for the additional coarse_output
        supervision when mask attention is enabled.
        """
        if self.is_ddp:
            mod = self.network.module
        else:
            mod = self.network
        if isinstance(mod, OptimizedModule):
            mod = mod._orig_mod
        
        mod.use_mask_attention = enabled
        self.use_mask_attention = enabled
        
        # Rebuild loss function to match the new output structure
        # When mask attention is enabled, we have an extra coarse_output to supervise
        self.loss = self._build_loss(include_coarse_supervision=enabled)
        
        status = "enabled" if enabled else "disabled"
        self.print_to_log_file(f"Mask attention {status}, loss function rebuilt")
    
    def train_step(self, batch: dict) -> dict:
        """
        Train step with AMP (Automatic Mixed Precision) support.
        Mask attention is handled internally within the network's forward pass.
        """
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        # When mask attention is enabled, we need to add an extra target for coarse_output
        # Output order: [final, coarse, ds1, ds2, ds3]
        # Target order: [final_target, ds1_target, ds2_target, ds3_target]
        # We need to insert a copy of final_target for coarse_output supervision
        if self.use_mask_attention and isinstance(target, list):
            # Insert a copy of full-resolution target at position 1 for coarse_output
            target = [target[0], target[0].clone()] + target[1:]

        self.optimizer.zero_grad(set_to_none=True)
        
        # Use autocast for mixed precision training (only on CUDA)
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            # Debug: print shapes on first batch after mask attention enabled
            if self.use_mask_attention and not hasattr(self, '_debug_printed'):
                self._debug_printed = True
                print(f"DEBUG train_step: use_mask_attention={self.use_mask_attention}")
                print(f"DEBUG train_step: len(output)={len(output)}, len(target)={len(target)}")
                for i, (o, t) in enumerate(zip(output, target)):
                    print(f"DEBUG train_step: output[{i}].shape={o.shape}, target[{i}].shape={t.shape}")
            l = self.loss(output, target)

        # Use grad_scaler if available (for AMP)
        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        
        return {'loss': l.detach().cpu().numpy()}
    
    def on_epoch_end(self):
        """
        Callback at the end of each epoch.
        Mask attention stays enabled; no warm-up switching.
        """
        super().on_epoch_end()
    
    def validation_step(self, batch: dict) -> dict:
        """
        Validation step - need to handle the extra coarse_output target when mask attention is enabled.
        """
        from nnunetv2.training.loss.dice import get_tp_fp_fn_tn
        
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        # When mask attention is enabled, add extra target for coarse_output
        # This is needed for loss calculation
        if self.use_mask_attention and isinstance(target, list):
            target_for_loss = [target[0], target[0].clone()] + target[1:]
        else:
            target_for_loss = target

        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            del data
            l = self.loss(output, target_for_loss)

        # We only need the output with the highest output resolution for metrics
        if self.enable_deep_supervision:
            output = output[0]
            target = target[0]

        # Compute metrics for online evaluation (Fake dice - green line)
        axes = [0] + list(range(2, output.ndim))

        if self.label_manager.has_regions:
            predicted_segmentation_onehot = (torch.sigmoid(output) > 0.5).long()
        else:
            output_seg = output.argmax(1)[:, None]
            predicted_segmentation_onehot = torch.zeros(output.shape, device=output.device, dtype=torch.float32)
            predicted_segmentation_onehot.scatter_(1, output_seg, 1)
            del output_seg

        if self.label_manager.has_ignore_label:
            if not self.label_manager.has_regions:
                mask = (target != self.label_manager.ignore_label).float()
                target[target == self.label_manager.ignore_label] = 0
            else:
                if target.dtype == torch.bool:
                    mask = ~target[:, -1:]
                else:
                    mask = 1 - target[:, -1:]
                target = target[:, :-1]
        else:
            mask = None

        tp, fp, fn, _ = get_tp_fp_fn_tn(predicted_segmentation_onehot, target, axes=axes, mask=mask)

        tp_hard = tp.detach().cpu().numpy()
        fp_hard = fp.detach().cpu().numpy()
        fn_hard = fn.detach().cpu().numpy()
        if not self.label_manager.has_regions:
            tp_hard = tp_hard[1:]
            fp_hard = fp_hard[1:]
            fn_hard = fn_hard[1:]

        return {'loss': l.detach().cpu().numpy(), 'tp_hard': tp_hard, 'fp_hard': fp_hard, 'fn_hard': fn_hard}
    # The network's forward pass handles mask attention internally.


nnUNetTrainer_WNet2D_MultiStructureHeads = nnUNetTrainer_WNet2D_MultiStructureHeads_MaskAttention
