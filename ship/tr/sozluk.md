---
title: Sözlük (EN ↔ TR)
description: Bu rehberde kullanılan İngilizce terimler ve Türkçe karşılıkları
order: 10
---

Komutlar, `#SBATCH` seçenekleri ve hata mesajları İngilizcedir. Bu yüzden rehberde her bölümde bir
terimi ilk kullandığımızda İngilizcesini parantez içinde veriyoruz. Türkçe karşılıklar mümkün olduğunca
[TRUBA kullanıcı belgelerinde](https://docs.truba.gov.tr/) geçen terimlerle aynıdır.

## Slurm ve küme

| English | Türkçe | Not |
|---|---|---|
| cluster | küme | TRUBA belgelerinde "hesaplama kümesi" |
| job | iş | `sbatch` ile gönderilen her şey bir iştir; `job ID` → iş numarası |
| job script, batch script | iş betiği | `#SBATCH` satırları olan bash betiği; TRUBA'da "Slurm betiği" de denir |
| submit | (iş) göndermek | `sbatch job.sbatch` |
| node | düğüm | |
| login node | giriş düğümü | TRUBA belgelerinde "kullanıcı arayüzü sunucusu" (ör. `cuda-ui`) |
| compute node | hesaplama düğümü | TRUBA belgelerinde "hesaplama sunucusu" (ör. `kolyoz07`) |
| queue | kuyruk | `squeue` kuyruğu gösterir |
| partition | bölüm (partition) | TRUBA belgeleri bölümlere de "kuyruk" der; `-p kolyoz-cuda` |
| account | hesap | işin kaynak kullanımının yazıldığı proje hesabı; `-A tbag197` |
| QoS (quality of service) | hizmet kalitesi (QoS) | süre ve kaynak üst sınırları, öncelik |
| allocation | kaynak tahsisi | Slurm'ün işinize ayırdığı düğüm, çekirdek ve GPU'lar |
| constraint | kısıt | `-C H100`: yalnızca bu özellikteki düğümler |
| core, CPU | çekirdek | `-c16`, `--cpus-per-task` |
| task | görev (task) | `--ntasks-per-node`; bu rehberde her görev bir GPU'yu süren bir Python süreci |
| process | süreç | |
| time limit, walltime | süre sınırı | `-t 00:45:00` |
| pending / running | beklemede / çalışıyor | `squeue` durum sütununda `PD` / `R` |
| interactive job | etkileşimli iş | `srun --pty bash` |
| priority, fair-share | öncelik, adil paylaşım | |
| requeue | yeniden kuyruğa alma | |
| signal | sinyal | `SIGUSR1`, `--signal=B:USR1@120` |
| scratch | scratch (geçici çalışma alanı) | `/arf/scratch/$USER` |
| home directory | ev dizini | |
| quota | kota | |
| module | modül | `module load ...` |

## Eğitim ve Lightning

| English | Türkçe | Not |
|---|---|---|
| distributed data parallel (DDP) | dağıtık veri paralelliği (DDP) | |
| rank, world size | rank (sıra numarası), dünya boyutu (world size) | `global_rank`, `WORLD_SIZE` |
| all-reduce | all-reduce | süreçlerin değerleri toplayıp sonucu paylaşması |
| checkpoint | kontrol noktası (checkpoint) | `last.ckpt`, `hpc_ckpt_1.ckpt` |
| resume | kaldığı yerden devam etmek | |
| epoch, step | epok (epoch), adım (step) | |
| batch size | yığın boyutu (batch size) | |
| learning rate | öğrenme oranı (learning rate) | |
| dataset | veri kümesi | |
| logging, logs | kayıt tutma, günlükler (logs) | |
| experiment tracking | deney takibi | |
| sanity check | sağlamlık testi (sanity check) | `sanity.sbatch` |
| environment, virtual environment | ortam, sanal ortam (venv) | |
| container, image | konteyner, imaj | Apptainer `.sif` dosyası |
| dry run | deneme çalıştırması | |
| smoke test | duman testi (smoke test) | birkaç adımlık hızlı CPU denemesi (`smoke_cpu.yaml`) |
| callback | geri çağırma (callback) | `ModelCheckpoint` gibi Lightning eklentileri |
| seed | tohum değeri (seed) | |
| rendezvous | buluşma noktası (rendezvous) | süreçlerin birbirini bulduğu adres ve port (`MASTER_ADDR`, `MASTER_PORT`) |
| throughput | işlem hızı (throughput) | |
| failure index | hata dizini | 8. bölüm |
| cheat sheet | hızlı başvuru kartı | 9. bölüm |
