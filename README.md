# ComfyUI-H3-Continuum-DWD

H3 Continuum'u pi-H3 DWD adapter'ıyla kullanmak için iki düğüm. Video, VAE decode yerine DWD pikselleriyle çözülür.

## Sorun

ComfyUI-piFlow, DWD piksellerini bellekte yalnızca son 4 örnekleme için tutuyor. Continuum her parçayı ayrı örnekliyor. 6 parçalık bir işte ilk iki parçanın pikselleri decode sırası gelmeden siliniyor ve DWD Decode hata veriyor.

## Düğümler

**H3 DWD Cache**

Model zincirine girer, modeli değiştirmeden geçirir. piFlow'un piksel sınırını `cache_size` değerine çıkarır. Bu değer en az `chunks` kadar olmalı. 0.3 MP ve 5 saniyelik bir parça yaklaşık 0.2 ile 0.45 GB RAM tutar.

**H3 Continuum DWD Decode**

Continuum sampler'ın `video_latents` çıkışını alır, her parçayı DWD pikselleriyle çözer. `vae` girişi isteğe bağlı. Bir parçanın pikselleri bellekte yoksa o parça bu VAE ile çözülür.

## Kurulum

```
cd ComfyUI/custom_nodes
git clone https://github.com/misutesu-desu/ComfyUI-H3-Continuum-DWD
```

Gerekenler:

- [ComfyUI-H3-Continuum](https://github.com/ukr8b3g-cmyk/ComfyUI-H3-Continuum), V3.9 sampler
- [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) v1.4.0 ya da üstü
- MiniMax H3 FL2VA int8 convrot modeli ve pi-H3 DWD adapter

## Örnek iş akışı

`workflows/minimax_h3_continuum_piH3_dwd.json` dosyasını ComfyUI'a sürükle. Ayarlar:

- pi-H3 4-step DWD adapter, pi-Flow Scheduler 4 adım, euler
- 2 adım için 2step DWD adapter'ı seç, scheduler'da `steps=2` yap
- LoRA düğümleri kapalı gelir. Kendi LoRA'nı seçip Ctrl+B ile aç.

## Bilinen sınır

`Review Each Chunk` ya da `Save + Auto Resume` kullanırken eski parçalar diskten yüklenirse DWD pikselleri bellekte olmaz. O parçalar bağlı VAE ile çözülür. Hiç VAE decode istemiyorsan `generation_mode = Full Run` seç ve iş bitmeden ComfyUI'ı kapatma.

## Destek

Düğümler ücretsiz. Uzun video üretiminde işine yaradıysa [GitHub Sponsors](https://github.com/sponsors/misutesu-desu) üzerinden destek olabilirsin, yeni H3 sürümlerine uyarlamayı sürdürmeme yardım eder.

## Lisans

MIT
