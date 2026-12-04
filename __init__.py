"""H3 Continuum ile pi-H3 DWD adapter'ını birlikte kullanmak için iki küçük düğüm.

piFlow, DWD piksellerini örneklemenin döndürdüğü latent'in parmak iziyle saklar ve yalnızca
son 4 örneklemeyi tutar. Continuum her parçayı ayrı örnekler ve bazı parçaların latent'ini
örneklemeden sonra değiştirir, bu yüzden parmak izi tutmayabilir.

"H3 DWD Cache" modele kendi örnekleme sarmalayıcısını ekler. Her örneklemede DWD
piksellerini o örneklemenin video latent'iyle birlikte saklar. "H3 Continuum DWD Decode"
önce piFlow'un parmak iziyle arar, bulamazsa aynı şekildeki latent'ler arasından en çok
örtüşeni seçer. Hiçbiri tutmazsa ve VAE bağlıysa VAE ile çözer.
"""

import collections
import logging
import sys


log = logging.getLogger("H3ContinuumDWD")

# (video latent, pixels) of the latest sampling runs, newest last
_RECORDS = collections.deque(maxlen=8)
_STATS = {"runs": 0, "with_pixels": 0}
WRAPPER_KEY = "h3_continuum_dwd"
MIN_MATCH_RATIO = 0.3


def _dwd_head():
    for name, module in list(sys.modules.items()):
        if name.endswith("modules.architectures.dwd_head") and hasattr(module, "DWD_PIXELS"):
            return module
    raise RuntimeError("ComfyUI-piFlow bulunamadı. ComfyUI-piFlow v1.4.0 ya da üstünü kur.")


def _output_video(output, latent_shapes):
    if latent_shapes is not None and len(latent_shapes) >= 2:
        import comfy.utils
        return comfy.utils.unpack_latents(output, latent_shapes)[0]
    if getattr(output, "is_nested", False):
        return output.unbind()[0]
    return output


def _record_wrapper(executor, noise, latent_image, sampler, sigmas, *args, latent_shapes=None, **kwargs):
    output = executor(noise, latent_image, sampler, sigmas, *args, latent_shapes=latent_shapes, **kwargs)
    _STATS["runs"] += 1
    try:
        head = _dwd_head()
        options = executor.class_obj.model_options.get("transformer_options", {})
        holder = options.get(head.DWD_PIXELS_KEY)
        pixels = getattr(holder, "pixels", None)
        if pixels is None:
            log.warning("DWD: örnekleme %d piksel üretmedi. Adapter DWD değil ya da son adım algılanmadı.",
                        _STATS["runs"])
            return output
        video = _output_video(output, latent_shapes).detach().to("cpu").contiguous().clone()
        _RECORDS.append((video, pixels))
        _STATS["with_pixels"] += 1
    except Exception as exc:
        log.warning("DWD: pikseller kaydedilemedi: %s", exc)
    return output


def _match_ratio(a, b):
    if tuple(a.shape) != tuple(b.shape):
        return -1.0
    return (a.float() == b.float()).float().mean().item()


def _find_pixels(latent):
    video = latent.unbind()[0] if getattr(latent, "is_nested", False) else latent
    video = video.detach().to("cpu")
    best_ratio, best_pixels = -1.0, None
    for stored, pixels in reversed(_RECORDS):
        ratio = _match_ratio(video, stored)
        if ratio > best_ratio:
            best_ratio, best_pixels = ratio, pixels
    if best_ratio >= MIN_MATCH_RATIO:
        return best_pixels, best_ratio
    return None, best_ratio


class H3DWDCache:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "cache_size": ("INT", {"default": 8, "min": 4, "max": 64,
                                       "tooltip": "Bellekte tutulacak DWD parça sayısı. En az chunks kadar olmalı. "
                                                  "0.3 MP ve 5 sn'lik bir parça yaklaşık 0.2 GB RAM tutar."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "H3 Continuum/DWD"

    def apply(self, model, cache_size):
        global _RECORDS
        import comfy.patcher_extension

        head = _dwd_head()
        size = max(int(cache_size), 4)
        head.MAX_DWD_PIXELS = size
        if _RECORDS.maxlen != size:
            _RECORDS = collections.deque(_RECORDS, maxlen=size)
        model = model.clone()
        model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, WRAPPER_KEY, _record_wrapper)
        return (model,)


class H3ContinuumDWDDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"samples": ("LATENT",)},
            "optional": {"vae": ("VAE", {"tooltip": "Yedek. Yalnızca bir parçanın DWD pikselleri bulunamazsa kullanılır."})},
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "H3 Continuum/DWD"

    def decode(self, samples, vae=None):
        head = _dwd_head()
        try:
            return (head.get_dwd_pixels(samples),)
        except RuntimeError:
            pass

        pixels, ratio = _find_pixels(samples["samples"])
        if pixels is not None:
            log.info("DWD: parça %%%.0f örtüşmeyle eşleşti.", ratio * 100)
            return (pixels.float(),)

        detail = "örnekleme sayısı %d, piksel üreten %d, saklanan %d, en iyi örtüşme %%%.0f" % (
            _STATS["runs"], _STATS["with_pixels"], len(_RECORDS), max(ratio, 0) * 100)
        if vae is None:
            raise RuntimeError(
                "Bu parçanın DWD pikselleri bulunamadı (%s). H3 DWD Cache model zincirinde mi, "
                "cache_size chunks'tan büyük mü kontrol et ya da vae girişini bağla." % detail)
        log.warning("DWD pikselleri bulunamadı, bu parça VAE ile çözülüyor (%s).", detail)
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
