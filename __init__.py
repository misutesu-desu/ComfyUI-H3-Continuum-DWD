"""H3 Continuum ile pi-H3 DWD adapter'ını birlikte kullanmak için iki küçük düğüm.

piFlow, DWD piksellerini bellekte yalnızca son 4 örnekleme için tutar. Continuum her
parçayı ayrı örnekler, 6 parçalık bir işte ilk iki parçanın pikselleri decode'a sıra
gelmeden silinir. "H3 DWD Cache" bu sınırı yükseltir, "H3 Continuum DWD Decode" de her
parçayı DWD pikselleriyle çözer. Piksel bulunamazsa ve VAE bağlıysa VAE ile çözer.
"""

import logging
import sys

log = logging.getLogger("H3ContinuumDWD")


def _dwd_head():
    for name, module in list(sys.modules.items()):
        if name.endswith("modules.architectures.dwd_head") and hasattr(module, "DWD_PIXELS"):
            return module
    raise RuntimeError("ComfyUI-piFlow bulunamadı. ComfyUI-piFlow v1.4.0 ya da üstünü kur.")


class H3DWDCache:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "cache_size": ("INT", {"default": 8, "min": 4, "max": 64,
                                       "tooltip": "Bellekte tutulacak DWD parça sayısı. En az chunks kadar olmalı. "
                                                  "0.3 MP ve 5 sn'lik bir parça yaklaşık 0.2-0.45 GB RAM tutar."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "H3 Continuum/DWD"

    def apply(self, model, cache_size):
        head = _dwd_head()
        head.MAX_DWD_PIXELS = max(int(cache_size), 4)
        return (model,)


class H3ContinuumDWDDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"samples": ("LATENT",)},
            "optional": {"vae": ("VAE", {"tooltip": "Yedek. Yalnızca bir parçanın DWD pikselleri bellekte yoksa kullanılır."})},
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "H3 Continuum/DWD"

    def decode(self, samples, vae=None):
        head = _dwd_head()
        try:
            return (head.get_dwd_pixels(samples),)
        except RuntimeError:
            if vae is None:
                raise RuntimeError(
                    "Bu parçanın DWD pikselleri bellekte yok. Ya H3 DWD Cache'teki cache_size chunks'tan küçük, "
                    "ya da parça Run Storage'dan geri yüklendi. cache_size'ı artır ya da vae girişini bağla."
                )
        log.warning("DWD pikselleri yok, bu parça VAE ile çözülüyor.")
        images = vae.decode(samples["samples"])
        if len(images.shape) == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return (images,)


NODE_CLASS_MAPPINGS = {
    "H3DWDCache": H3DWDCache,
    "H3ContinuumDWDDecode": H3ContinuumDWDDecode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3DWDCache": "H3 DWD Cache",
    "H3ContinuumDWDDecode": "H3 Continuum DWD Decode",
}
