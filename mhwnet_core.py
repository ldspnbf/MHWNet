"""Core PyTorch implementation of MHWNet (Mask-guided Hierarchical W-shaped Network).

This module contains the core methodological components introduced in the paper:
1. MDCFBlock:
   Multi-scale Dilated Convolutional Fusion Block with parallel 3x3 convolutions
   (dilation rates 1 and 3) followed by 1x1 channel fusion.
2. MaskAttention:
   Lightweight 1x1 Conv-BN-Sigmoid spatial gate conditioned on concatenated
   head features and continuous coarse class probability maps.
3. StructureSpecificHead:
   Structure-specific prediction head that reuses its MDCFBlock feature transform (M_k)
   and 1x1 classifier (W_k) between the coarse pass and the probability-guided refined pass.
4. WNet2D_MultiStructureHeads (MHWNet):
   Shared dual-path W-shaped 2D encoder-decoder backbone coupled with one background head
   and K-1 foreground structure-specific heads performing single-pass in-forward refinement.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath


BNNorm2d = nn.BatchNorm2d
Activation = nn.GELU


class up_conv(nn.Module):
    def __init__(self, ch_in: int, ch_out: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=False),
            BNNorm2d(ch_out),
            Activation(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x)


class down_conv(nn.Module):
    def __init__(self, ch_in: int, ch_out: int):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=2, padding=1, bias=False),
            BNNorm2d(ch_out),
            Activation(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(x)


class MDCFBlock(nn.Module):
    """Multi-scale Dilated Convolutional Fusion Block (MDCFBlock).

    Applies parallel 3x3 convolutions with dilation rates (1, 3), followed by
    concatenation and a 1x1 fusion convolution.
    """

    def __init__(self, inplanes: int, planes: int, dilation_rates=(1, 3)):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        inplanes,
                        planes,
                        kernel_size=3,
                        padding=rate,
                        dilation=rate,
                        bias=False,
                    ),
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        multi_scale = [branch(x) for branch in self.branches]
        return self.fuse(torch.cat(multi_scale, dim=1))


class MaskAttention(nn.Module):
    """In-forward probability-guided spatial attention gate.

    Computes A_k = sigmoid(BN(V_k([F_k, p_k]))) and modulates F_k elementwise.
    """

    def __init__(self, in_channels: int):
        super().__init__()
        self.attention_conv = nn.Sequential(
            nn.Conv2d(in_channels + 1, in_channels, kernel_size=1, bias=False),
            BNNorm2d(in_channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is not None:
            if mask.shape[-2:] != x.shape[-2:]:
                mask = F.interpolate(mask, size=x.shape[-2:], mode="bilinear", align_corners=False)
            attention = self.attention_conv(torch.cat([x, mask], dim=1))
            x = x * attention
        return x


class StructureSpecificHead(nn.Module):
    """Lightweight structure-specific head with parameter-reusing coarse-to-fine refinement.

    Reuses M_k (self.mdcf) and W_k (self.final_conv) across:
      1. forward_without_attention: coarse logit c_k = W_k(M_k(G))
      2. forward_with_attention:    refined logit r_k = W_k(M_k(G) * A_k)
    """

    def __init__(self, in_channels: int, mid_channels: int | None = None, use_mask_attention: bool = True):
        super().__init__()
        if mid_channels is None:
            mid_channels = in_channels // 2
        self.use_mask_attention = use_mask_attention
        self.mid_channels = mid_channels
        self.mdcf = MDCFBlock(in_channels, mid_channels, dilation_rates=(1, 3))
        if use_mask_attention:
            self.mask_attn = MaskAttention(mid_channels)
        self.final_conv = nn.Conv2d(mid_channels, 1, kernel_size=1, stride=1, padding=0)

    def forward_without_attention(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.mdcf(x)
        return self.final_conv(feat)

    def forward_with_attention(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        feat = self.mdcf(x)
        if self.use_mask_attention and mask is not None:
            feat = self.mask_attn(feat, mask)
        return self.final_conv(feat)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_with_attention(x, mask)


class OPE(nn.Module):
    def __init__(self, inplanes: int, planes: int):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, inplanes, 3, stride=1, padding=1)
        self.bn1 = BNNorm2d(inplanes)
        self.act = Activation()
        self.down = down_conv(inplanes, planes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.act(self.bn1(self.conv1(x))))


class local_block(nn.Module):
    def __init__(self, inplanes: int, hidden_planes: int, planes: int, groups: int = 1, down_or_up: str | None = None, dilation_rates=(1, 3)):
        super().__init__()
        blocks = [MDCFBlock(inplanes=inplanes, planes=hidden_planes, dilation_rates=dilation_rates)]
        if down_or_up is None:
            if hidden_planes != planes:
                raise ValueError("hidden_planes must equal planes when down_or_up is None")
        elif down_or_up == "down":
            blocks.append(down_conv(hidden_planes, planes))
        elif down_or_up == "up":
            blocks.append(up_conv(hidden_planes, planes))
        else:
            raise ValueError(f"Unsupported down_or_up option: {down_or_up}")
        self.BasicBlock = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.BasicBlock(x)


class Pooling(nn.Module):
    def __init__(self, pool_size: int = 3):
        super().__init__()
        self.pool = nn.AvgPool2d(pool_size, stride=1, padding=pool_size // 2, count_include_pad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(x) - x


class GroupNorm(nn.GroupNorm):
    def __init__(self, num_channels: int, **kwargs):
        super().__init__(1, num_channels, **kwargs)


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.act = Activation()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class global_block(nn.Module):
    def __init__(self, in_dim: int, dim: int, num_heads: int, pool_size: int = 3, mlp_ratio: float = 4.0, drop: float = 0.0, drop_path: float = 0.0, sr_ratio: int = 1):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, dim, kernel_size=3, padding=1)
        self.norm1 = GroupNorm(dim)
        self.attn = Pooling(pool_size=pool_size)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = GroupNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), out_features=dim, drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class WNet2D_MultiStructureHeads(nn.Module):
    """Mask-guided Hierarchical W-shaped Network (MHWNet).

    Combines a dual-path W-shaped encoder-decoder backbone with K structure-specific
    heads and single-pass in-forward probability-guided refinement.
    """

    def __init__(
        self,
        in_channel: int,
        num_classes: int,
        deep_supervised: bool = True,
        layer_channel=(16, 32, 64, 128, 256),
        global_dim=(8, 16, 32, 64, 128),
        num_heads=(1, 2, 4, 8),
        sr_ratio=(8, 4, 2, 1),
        use_mask_attention: bool = True,
        head_mid_channels: int | None = None,
        mask_mode: str = "probs",
    ):
        super().__init__()
        self.deep_supervised = deep_supervised
        self.num_classes = num_classes
        self.use_mask_attention = use_mask_attention
        self.mask_mode = mask_mode

        if head_mid_channels is None:
            head_mid_channels = layer_channel[0] // 2

        self.input_l0 = nn.Sequential(
            nn.Conv2d(in_channel, layer_channel[0], kernel_size=3, stride=1, padding=1),
            BNNorm2d(layer_channel[0]),
            Activation(),
            nn.Conv2d(layer_channel[0], layer_channel[0], kernel_size=3, stride=1, padding=1),
            BNNorm2d(layer_channel[0]),
            Activation(),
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
        self.decoder1_l4_local = local_block(layer_channel[4], layer_channel[4], layer_channel[3], down_or_up="up")
        self.decoder1_l4_global = global_block(layer_channel[4], global_dim[4], num_heads=num_heads[3], sr_ratio=sr_ratio[3])
        self.decoder1_l3_local = local_block(layer_channel[3] + global_dim[3], layer_channel[3], layer_channel[2], down_or_up="up")
        self.decoder1_l3_global = global_block(layer_channel[3] + global_dim[3], global_dim[3], num_heads=num_heads[2], sr_ratio=sr_ratio[2])
        self.decoder1_l2_local = local_block(layer_channel[2] + global_dim[2], layer_channel[2], layer_channel[1], down_or_up="up")
        self.decoder1_l2_global = global_block(layer_channel[2] + global_dim[2], global_dim[2], num_heads=num_heads[1], sr_ratio=sr_ratio[1])
        self.decoder1_l1_local = local_block(layer_channel[1] + global_dim[1], layer_channel[1], layer_channel[0], down_or_up="up")
        self.decoder1_l1_global = global_block(layer_channel[1] + global_dim[1], global_dim[1], num_heads=num_heads[0], sr_ratio=sr_ratio[0])

        # Encoder 2
        self.encoder2_l1_local = local_block(layer_channel[0] + global_dim[0], layer_channel[0], layer_channel[1], down_or_up="down")
        self.encoder2_l1_global = global_block(layer_channel[0] + global_dim[0], global_dim[0], num_heads=num_heads[0], sr_ratio=sr_ratio[0])
        self.encoder2_l2_local = local_block(layer_channel[1] + global_dim[1], layer_channel[1], layer_channel[2], down_or_up="down")
        self.encoder2_l2_global = global_block(layer_channel[1] + global_dim[1], global_dim[1], num_heads=num_heads[1], sr_ratio=sr_ratio[1])
        self.encoder2_l3_local = local_block(layer_channel[2] + global_dim[2], layer_channel[2], layer_channel[3], down_or_up="down")
        self.encoder2_l3_global = global_block(layer_channel[2] + global_dim[2], global_dim[2], num_heads=num_heads[2], sr_ratio=sr_ratio[2])
        self.encoder2_l4_local = local_block(layer_channel[3] + global_dim[3], layer_channel[3], layer_channel[4], down_or_up="down")
        self.encoder2_l4_global = global_block(layer_channel[3] + global_dim[3], global_dim[3], num_heads=num_heads[3], sr_ratio=sr_ratio[3])

        # Decoder 2
        self.decoder2_l4_local = local_block(layer_channel[4] + global_dim[4], layer_channel[4], layer_channel[3], down_or_up="up")
        self.decoder2_l3_local = local_block(layer_channel[3] + global_dim[3], layer_channel[3], layer_channel[2], down_or_up="up")
        self.decoder2_l2_local = local_block(layer_channel[2] + global_dim[2], layer_channel[2], layer_channel[1], down_or_up="up")
        self.decoder2_l1_local = local_block(layer_channel[1] + global_dim[1], layer_channel[1], layer_channel[0], down_or_up="up")
        self.shared_feature_process = local_block(layer_channel[0] + global_dim[0], layer_channel[0], layer_channel[0], down_or_up=None)

        # Structure-specific heads (k = 0 background; k = 1..K-1 foreground)
        self.background_head = StructureSpecificHead(
            in_channels=layer_channel[0],
            mid_channels=head_mid_channels,
            use_mask_attention=False,
        )
        self.structure_heads = nn.ModuleList(
            [
                StructureSpecificHead(
                    in_channels=layer_channel[0],
                    mid_channels=head_mid_channels,
                    use_mask_attention=use_mask_attention,
                )
                for _ in range(num_classes - 1)
            ]
        )

        if self.deep_supervised:
            self.ds_bg_head_l1 = StructureSpecificHead(layer_channel[1], head_mid_channels, use_mask_attention=False)
            self.ds_bg_head_l2 = StructureSpecificHead(layer_channel[2], head_mid_channels, use_mask_attention=False)
            self.ds_bg_head_l3 = StructureSpecificHead(layer_channel[3], head_mid_channels, use_mask_attention=False)
            self.ds_heads_l1 = nn.ModuleList(
                [StructureSpecificHead(layer_channel[1], head_mid_channels, use_mask_attention=False) for _ in range(num_classes - 1)]
            )
            self.ds_heads_l2 = nn.ModuleList(
                [StructureSpecificHead(layer_channel[2], head_mid_channels, use_mask_attention=False) for _ in range(num_classes - 1)]
            )
            self.ds_heads_l3 = nn.ModuleList(
                [StructureSpecificHead(layer_channel[3], head_mid_channels, use_mask_attention=False) for _ in range(num_classes - 1)]
            )

    def forward(self, x: torch.Tensor):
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

        x_e2_l4 = torch.cat((x_e2_l4_local, x_d1_l4_global), dim=1)
        x_d2_l3_local = self.decoder2_l4_local(x_e2_l4)
        x_d2_l3 = torch.cat((x_d2_l3_local, x_e2_l3_global), dim=1)
        x_d2_l2_local = self.decoder2_l3_local(x_d2_l3)
        x_d2_l2 = torch.cat((x_d2_l2_local, x_e2_l2_global), dim=1)
        x_d2_l1_local = self.decoder2_l2_local(x_d2_l2)
        x_d2_l1 = torch.cat((x_d2_l1_local, x_e2_l1_global), dim=1)
        x_d2_l0_local = self.decoder2_l1_local(x_d2_l1)
        x_d2_l0 = torch.cat((x_d2_l0_local, x_e2_l0_global), dim=1)
        G_shared = self.shared_feature_process(x_d2_l0)

        outputs = []
        if self.deep_supervised:
            ds3 = [self.ds_bg_head_l3(x_d2_l3_local, None)] + [h(x_d2_l3_local, None) for h in self.ds_heads_l3]
            outputs.append(torch.cat(ds3, dim=1))
            ds2 = [self.ds_bg_head_l2(x_d2_l2_local, None)] + [h(x_d2_l2_local, None) for h in self.ds_heads_l2]
            outputs.append(torch.cat(ds2, dim=1))
            ds1 = [self.ds_bg_head_l1(x_d2_l1_local, None)] + [h(x_d2_l1_local, None) for h in self.ds_heads_l1]
            outputs.append(torch.cat(ds1, dim=1))

        # Step 1: Coarse pass without mask gating
        coarse_bg = self.background_head.forward_without_attention(G_shared)
        coarse_fg = [head.forward_without_attention(G_shared) for head in self.structure_heads]
        coarse_output = torch.cat([coarse_bg] + coarse_fg, dim=1)

        # Step 2: In-forward probability-guided refinement
        if self.use_mask_attention:
            coarse_probs = torch.softmax(coarse_output, dim=1)
            refined_fg = []
            for i, head in enumerate(self.structure_heads):
                if self.mask_mode == "identity":
                    refined = head.forward_without_attention(G_shared)
                else:
                    prob_k = coarse_probs[:, i + 1 : i + 2, :, :]
                    if self.mask_mode == "detached":
                        prob_k = prob_k.detach()
                    elif self.mask_mode == "zeros":
                        prob_k = torch.zeros_like(prob_k)
                    refined = head.forward_with_attention(G_shared, prob_k)
                refined_fg.append(refined)
            final_output = torch.cat([coarse_bg] + refined_fg, dim=1)
            outputs.append(coarse_output)
        else:
            final_output = coarse_output

        outputs.append(final_output)
        outputs = outputs[::-1]  # [R, C, Y^{1/2}, Y^{1/4}, Y^{1/8}]
        return outputs if self.deep_supervised else outputs[0]


MHWNet = WNet2D_MultiStructureHeads
