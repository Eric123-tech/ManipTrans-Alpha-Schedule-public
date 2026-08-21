from pathlib import Path


_ASSET_DIR = Path(__file__).resolve().parents[3] / "assets" / "mano_urdf"
_EXACT_ASSETS_PRESENT = all(
    (_ASSET_DIR / asset_name).is_file() for asset_name in ("rh_mano_exact.urdf", "lh_mano_exact.urdf")
)


if _EXACT_ASSETS_PRESENT:
    from .base import DexHand
    from .decorators import register_dexhand
    from abc import ABC
    import numpy as np
    from main.dataset.transform import aa_to_rotmat


    class Artimano(DexHand, ABC):
        """
        Exact-MANO kinematic layout:
          Links:  palm + 5*(proximal, intermediate, distal, tip)  -> 21 bodies
          DOFs :  thumb{cmc,mcp,ip} + 4*(mcp,pip,dip)             -> 15 revolute
        """

        def __init__(self):
            super().__init__()
            self._urdf_path = None
            self.side = None
            self.name = "artimano"
            self.self_collision = True

            self.body_names = [
                "palm",
                "thumb_proximal",
                "thumb_intermediate",
                "thumb_distal",
                "thumb_tip",
                "index_proximal",
                "index_intermediate",
                "index_distal",
                "index_tip",
                "middle_proximal",
                "middle_intermediate",
                "middle_distal",
                "middle_tip",
                "ring_proximal",
                "ring_intermediate",
                "ring_distal",
                "ring_tip",
                "pinky_proximal",
                "pinky_intermediate",
                "pinky_distal",
                "pinky_tip",
            ]

            self.dof_names = [
                "j_thumb_cmc",
                "j_thumb_mcp",
                "j_thumb_ip",
                "j_index_mcp",
                "j_index_pip",
                "j_index_dip",
                "j_middle_mcp",
                "j_middle_pip",
                "j_middle_dip",
                "j_ring_mcp",
                "j_ring_pip",
                "j_ring_dip",
                "j_pinky_mcp",
                "j_pinky_pip",
                "j_pinky_dip",
            ]

            self.hand2dex_mapping = {
                "wrist": ["palm"],
                "thumb_proximal": ["thumb_proximal"],
                "thumb_intermediate": ["thumb_intermediate"],
                "thumb_distal": ["thumb_distal"],
                "thumb_tip": ["thumb_tip"],
                "index_proximal": ["index_proximal"],
                "index_intermediate": ["index_intermediate"],
                "index_distal": ["index_distal"],
                "index_tip": ["index_tip"],
                "middle_proximal": ["middle_proximal"],
                "middle_intermediate": ["middle_intermediate"],
                "middle_distal": ["middle_distal"],
                "middle_tip": ["middle_tip"],
                "ring_proximal": ["ring_proximal"],
                "ring_intermediate": ["ring_intermediate"],
                "ring_distal": ["ring_distal"],
                "ring_tip": ["ring_tip"],
                "pinky_proximal": ["pinky_proximal"],
                "pinky_intermediate": ["pinky_intermediate"],
                "pinky_distal": ["pinky_distal"],
                "pinky_tip": ["pinky_tip"],
            }
            self.dex2hand_mapping = self.reverse_mapping(self.hand2dex_mapping)
            assert len(self.dex2hand_mapping.keys()) == len(self.body_names)

            self.contact_body_names = [
                "thumb_distal",
                "index_distal",
                "middle_distal",
                "ring_distal",
                "pinky_distal",
            ]

            self.bone_links = [
                [0, 1],
                [0, 5],
                [0, 9],
                [0, 13],
                [0, 17],
                [1, 2],
                [2, 3],
                [3, 4],
                [5, 6],
                [6, 7],
                [7, 8],
                [9, 10],
                [10, 11],
                [11, 12],
                [13, 14],
                [14, 15],
                [15, 16],
                [17, 18],
                [18, 19],
                [19, 20],
            ]

            self.weight_idx = {
                "thumb_tip": [4],
                "index_tip": [8],
                "middle_tip": [12],
                "ring_tip": [16],
                "pinky_tip": [20],
                "level_1_joints": [1, 2, 5, 6, 9, 10, 13, 14, 17, 18],
                "level_2_joints": [3, 7, 11, 15, 19],
            }

            self.Kp_rot = 0.3
            self.Ki_rot = 0.01
            self.Kd_rot = 0.005
            self.Kp_pos = 10
            self.Ki_pos = 0.003
            self.Kd_pos = 0.5

        def __str__(self):
            return self.name


    @register_dexhand("artimano_rh")
    class ArtimanoRH(Artimano):
        def __init__(self):
            super().__init__()
            self._urdf_path = "assets/mano_urdf/rh_mano_exact.urdf"
            self.side = "rh"
            self.relative_rotation = aa_to_rotmat(np.array([0.0, 0.0, 0.0]))

        def __str__(self):
            return super().__str__() + "_rh"


    @register_dexhand("artimano_lh")
    class ArtimanoLH(Artimano):
        def __init__(self):
            super().__init__()
            self._urdf_path = "assets/mano_urdf/lh_mano_exact.urdf"
            self.side = "lh"
            self.relative_rotation = aa_to_rotmat(np.array([0.0, 0.0, 0.0]))

        def __str__(self):
            return super().__str__() + "_lh"
else:
    # This repo ships the legacy MANO URDFs only. Re-export the matching
    # implementation so `dexhand=artimano` resolves deterministically.
    from .artimano_real import Artimano, ArtimanoRH, ArtimanoLH
