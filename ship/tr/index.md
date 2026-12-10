---
title: Slurm × Lightning
description: TRUBA'da sıfırdan çok düğümlü bir PyTorch Lightning DDP işine
en-source: ship/index.md
en-sha256: a0c6605edbac812e
---

Bu rehber, [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/)'ı zaten bilen ve bir
üniversite yüksek başarımlı hesaplama (HPC) kümesinde model eğitmek isteyen öğrenciler için yazıldı.
Rehberin sonunda aynı eğitim kodunu önce tek bir GPU'da, ardından birden çok düğüme (node) yayılmış
birden çok GPU'da, **TRUBA** üzerinde (ULAKBİM, ARF `kolyoz-cuda`) çalıştırmış olacaksınız. Süre
sınırını (time limit) atlatan kontrol noktalarınız (checkpoint) ve sonradan okuyabileceğiniz
günlükleriniz (logs) de olacak.

Buradaki her şey çalışan bir şablon depodan geliyor:
[github.com/TahaK/slurm-lightning](https://github.com/TahaK/slurm-lightning). Depoyu klonlayın ve
adım adım birlikte ilerleyin.

## Ne inşa edeceksiniz

```text
 your laptop ──ssh/VPN──► login node ──sbatch──► Slurm ──srun──► N nodes × G GPUs
                          (cuda-ui, altay)                       one Python process per GPU,
                          edit, setup, submit                    all joined by NCCL (DDP)
```

1. `LightningModule` olarak yazılmış, [`LightningCLI`](https://lightning.ai/docs/pytorch/stable/cli/lightning_cli.html)
   ve YAML dosyalarıyla yapılandırılan küçük bir CIFAR-10 sınıflandırıcısı.
2. Her küme için bir kez yapılan **ortam kurulumu**: scratch alanında bir Apptainer imajı ya da bir
   `uv` sanal ortamı (virtualenv).
3. Saatlerce eğitime başlamadan önce, kaynak tahsisindeki (allocation) her GPU'nun diğer tüm GPU'larla
   haberleşebildiğini kanıtlayan bir **sağlamlık testi** (sanity check) işi (job).
4. Tek GPU ve çok düğüm için, Slurm yerleşimiyle Lightning `Trainer` ayarlarının birbirinden
   kopamayacağı **sbatch şablonları**.
5. Süre sınırından kısa süre önce **otomatik kontrol noktası alma ve yeniden kuyruğa alma** (requeue);
   bir sonraki kaynak tahsisinde kaldığı yerden devam etme.
6. Varsayılan olarak CSV ve TensorBoard günlükleri; isteğe bağlı olarak çevrimdışı modda
   Weights & Biases.

## Bu rehber nasıl okunmalı

| Bölüm | Neler öğreneceksiniz |
|---|---|
| [1. Slurm'ün zihinsel modeli](01_slurm.md) | Giriş ve hesaplama düğümleri, bölümler (partition), hesaplar (account), QoS, depolama |
| [2. Lightning, Slurm'e nasıl oturur](02_lightning_on_slurm.ipynb) | `SLURMEnvironment`, `num_nodes`/`devices` ↔ `--nodes`/`--ntasks-per-node`, neden `srun` |
| [3. Ortamınızı kurmak](03_environment.ipynb) | Apptainer ya da `uv` venv, veriler scratch'te, küme küme |
| [4. İlk GPU işiniz](04_first_job.ipynb) | Model, yapılandırmalar, sağlamlık testi, `sbatch`/`squeue`/`sacct` |
| [5. Çok düğümlü DDP](05_multinode.ipynb) | Ölçeklendirme, yığın boyutu ve öğrenme oranı, NCCL ve InfiniBand |
| [6. Kontrol noktaları, süre sınırları ve yeniden kuyruğa alma](06_checkpoints.ipynb) | `last.ckpt`, SIGUSR1, `--signal`, otomatik devam |
| [7. Kayıt tutma ve deney takibi](07_logging.ipynb) | CSV, SSH üzerinden TensorBoard, W&B çevrimdışı + eşitleme |
| [8. Hata ayıklama ve hata dizini](08_debugging.md) | Gerçekten karşılaşacağınız hatalar için belirti → neden → çözüm |
| [9. Küme hızlı başvuru kartları](09_cheatsheets.md) | TRUBA ve UHeM, her biri tek sayfada |
| [Sözlük](sozluk.md) | Komutlarda ve hata mesajlarında gördüğünüz İngilizce terimlerin Türkçe karşılıkları |

2–7. bölümler Jupyter not defterleridir ve içlerindeki her Python hücresi CI'da bir CPU üzerinde
çalıştırılır. Kabuk (shell) komutları ve sbatch betikleri gösterilir ama CI'da asla çalıştırılmaz.
Bu kısımlar gerçek kümelerde denetlenir; bkz.
[`docs/VERIFY.md`](https://github.com/TahaK/slurm-lightning/blob/main/docs/VERIFY.md).

:::{.callout-note}
## Neyin nerede test edildiği
Python kodu, yapılandırmalar ve betiklerin kabuk mantığı her commit'te test edilir. Betikler sahte bir
`srun` üzerinden CPU'da baştan sona çalışır. **TRUBA** betikleri 2026-12-09'da kümede doğrulandı:
kurulum, tek GPU'luk sağlamlık testi, InfiniBand üzerinden 2 düğümlü DDP ve kontrol noktası/yeniden
kuyruğa alma/devam. İş numaraları ve günlükler
[`docs/VERIFY.md`](https://github.com/TahaK/slurm-lightning/blob/main/docs/VERIFY.md) dosyasındadır.
**Diğer kümeler (ör. UHeM, İTÜ): planlanıyor.** Depoda taslak UHeM betikleri ve UHeM'in herkese açık
wiki'sinden derlenmiş bir hızlı başvuru kartı var. Bunlar isteğe bağlıdır, Altay'da **test
edilmemiştir** ve geçtikleri her yerde *doğrulanmamış* olarak işaretlenmiştir.
:::

## Hızlı başlangıç (bunu daha önce yaptıysanız)

```bash
# on TRUBA's GPU login node (cuda-ui, VPN), in scratch
cd /arf/scratch/$USER
git clone https://github.com/TahaK/slurm-lightning && cd slurm-lightning
srun -p kolyoz-cuda -A tbag197 -N1 -n1 -c16 --gres=gpu:1 -C H100 -t 00:45:00 --pty \
     bash scripts/truba/setup_env.sh                      # once: Apptainer image + CIFAR-10
sbatch scripts/truba/sanity.sbatch                         # 1 GPU: all-reduce check
sbatch -N 2 scripts/truba/train.sbatch                     # 2 nodes × 1 GPU DDP training
```

Slurm mantığını hiçbir küme olmadan önce kendi dizüstü bilgisayarınızda denemek için:

```bash
pip install -e ".[dev]"
python -m slurm_lightning.fake_srun --nodes 2 --ntasks-per-node 1 -- python -m slurm_lightning.sanity_check
```
