---
title: 1. Slurm'ün zihinsel modeli
description: Giriş düğümleri, hesaplama düğümleri, bölümler, hesaplar, QoS ve depolama; her birinin sizin için neden önemli olduğu
en-source: ship/01_slurm.md
en-sha256: 7dace34e2de081cb
---

Bir küme (cluster), oturum açtığınız büyük bir bilgisayar değildir. Bir iş zamanlayıcının (Slurm)
herkese küçük zaman dilimleri hâlinde kiraladığı çok sayıda bilgisayardır. İnsanların ilk haftalarında
yaşadığı sorunların çoğu, giriş düğümüne (login node) kişisel bir iş istasyonu gibi davranmaktan
kaynaklanır. Bu bölüm, bundan kaçınmanızı sağlayacak resmi çiziyor.

## Giriş düğümleri ve hesaplama düğümleri

```text
                 ┌──────────────── the cluster ─────────────────────────────────────┐
 you ──VPN+ssh──►│ login node (TRUBA: cuda-ui · UHeM: altay)                        │
                 │   edit files, git, setup scripts, sbatch / squeue / sacct        │
                 │        │ sbatch job.sbatch                                       │
                 │        ▼                                                         │
                 │   Slurm controller ── queue ── decides when and where you run   │
                 │        │                                                         │
                 │        ▼ (minutes or hours later)                                │
                 │   compute nodes: kolyoz07, kolyoz31, ... each 4 GPUs, 64 cores   │
                 │   your job runs here; usually no internet                        │
                 │                                                                  │
                 │   shared file systems (/arf/scratch, /ari/users) visible from all│
                 └──────────────────────────────────────────────────────────────────┘
```

- **Giriş düğümü** (TRUBA belgelerinde "kullanıcı arayüzü sunucusu"): tüm kullanıcılar tarafından
  paylaşılır. Dosya düzenlemek, kurulum yapmak, iş göndermek ve işleri izlemek için kullanın. Orada
  model **eğitmeyin**, büyük veri kümelerini ön işlemeyin ve uzun süren Python süreçleri çalıştırmayın;
  yöneticiler bu süreçleri sonlandırır, diğer kullanıcılar da rahatsız olur.
- **Hesaplama düğümleri** (compute nodes): işlerin (job) çalıştığı yer. Bunlara yalnızca Slurm
  üzerinden erişirsiniz (`sbatch` ile ya da etkileşimli bir kabuk için `srun` ile). Genellikle
  **internete erişemezler**; bu yüzden işinizin ihtiyaç duyduğu her şey (paketler, veri kümeleri,
  önceden eğitilmiş ağırlıklar) iş başlamadan önce paylaşımlı dosya sisteminde hazır olmalıdır.
- **Paylaşımlı dosya sistemleri**: aynı yollar hem giriş düğümünde hem de her hesaplama düğümünde
  vardır. Kodunuz, verileriniz ve kontrol noktalarınız bir taraftan diğerine bu sayede ulaşır.

## İşler, adımlar ve görevler

Slurm'e `sbatch` ile bir **iş betiği** (batch script) verirsiniz. Betikteki `#SBATCH` satırları kaynak
isteğidir; geri kalanı sıradan bir bash betiğidir ve kaynak tahsisinin (allocation) ilk düğümünde
**bir kez** çalışır.

Betiğin içinde `srun` bir **iş adımı** (job step) başlatır: bir komutun *n* kopyasını (**görev**, task)
ayrılan düğümlere dağıtarak çalıştırır ve her kopyaya kim olduğunu ortam değişkenleriyle
(`SLURM_PROCID`, `SLURM_LOCALID`, `SLURM_NODEID`, ...) bildirir. Dağıtık eğitimde **GPU başına bir
görev** isteriz; [2. bölüm](02_lightning_on_slurm.ipynb) Lightning'in bu değişkenleri nasıl okuduğunu
gösteriyor.

```bash
#SBATCH --nodes=2              # 2 machines
#SBATCH --ntasks-per-node=4    # 4 tasks (processes) on each
#SBATCH --gres=gpu:4           # 4 GPUs on each
#SBATCH --cpus-per-task=16     # 16 cores for each task (its dataloader workers)
#SBATCH --time=12:00:00        # wall-clock limit; the job is killed when it runs out
srun python train.py           # 8 copies of train.py: ranks 0..7
```

## Bölümler, hesaplar ve QoS

| Terim | Nedir | TRUBA | UHeM (doğrulanmamış) |
|---|---|---|---|
| **Bölüm** (partition, `-p`) | Kendi sınırları olan, benzer düğümlerden oluşan bir havuz | `kolyoz-cuda` (H100/H200), en fazla 3 gün | `a100q` (düğüm başına 1× A100), `a100x4q` (düğüm başına 4× A100) |
| **Hesap** (account, `-A`) | Kullanılan saatlerin kimin hesabına yazıldığı | projeniz, ör. `tbag197` | projeniz; `projelerim` ile listelenir |
| **QoS** (`--qos`) | Öncelik ve sınır kademesi | `normal` | — |
| **Kısıt** (constraint, `-C`) | Şart koştuğunuz bir düğüm özelliği | `H100` ya da `H200` (zorunlu) | — |
| **GRES** (`--gres`) | Genel kaynaklar: düğüm başına GPU | `gpu:1`–`gpu:4` | `gpu:1` (a100q), `gpu:4` (a100x4q) |

TRUBA belgeleri bölümlere "kuyruk" da der. Bölüm sınırları değişebilir; kümede kendiniz kontrol edin:

```bash
sinfo -s                                  # partitions, node counts and states
scontrol show partition kolyoz-cuda       # MaxTime, MaxNodes, ...
sacctmgr show assoc user=$USER format=account,partition,qos   # what you're allowed to use
```

## Kuyruk: işiniz neden PENDING durumunda

Slurm işleri önceliğe (adil paylaşım, bekleme süresi, boyut) göre çalıştırır ve aradaki boşlukları
sığan işlerle doldurur (backfill). Bir işin daha erken başlamasını iki şey sağlar:

1. **En fazlasını değil, ihtiyacınız kadarını isteyin.** 2 saatlik bir istek, 3 günlük bir isteğin
   asla sığamayacağı backfill boşluklarına sığar. Kısa işler artı otomatik yeniden kuyruğa alma
   ([6. bölüm](06_checkpoints.ipynb)), tek bir dev işten daha iyidir.
2. **Küçük şekiller daha kolay yerleşir.** Her birinde birer GPU olan iki düğüm, iki tam düğümün
   boşalmasından çok önce başlayabilir.

```bash
squeue --me                               # your jobs; the REASON column explains PENDING
squeue --me --start                       # Slurm's (rough) start-time estimate
sacct -j <jobid> --format=JobID,State,Elapsed,ExitCode,NodeList   # after it ran
scancel <jobid>
```

## Depolama: ne nereye konur

| Ne | TRUBA | UHeM (doğrulanmamış) | Neden |
|---|---|---|---|
| Kod (bu depo) | `/arf/scratch/$USER/slurm-lightning` | `/ari/users/$USER/slurm-lightning` | İşler onu okur, günlükler yanına yazılır |
| Ortam | `/arf/scratch/$USER` üzerinde Apptainer `.sif` ya da venv | `/ari/users/$USER` üzerinde venv | Çok sayıda küçük dosya; ev dizinine koymayın |
| Veri kümeleri | `/arf/scratch/$USER/data` | `/ari/users/$USER/data` (ya da her işte `/YEREL`'e kopyalayın) | Paylaşımlı dosya sistemi, tüm düğümlerden görünür |
| Slurm günlükleri, kontrol noktaları | `/arf/scratch/$USER/...` | `/ari/users/$USER/...` | TRUBA, iş çıktılarının scratch'te olmasını şart koşar |
| Düğüme yerel disk | `/tmp` (her kolyoz düğümünde ≈7 TB NVMe) | `/YEREL` (iş bitince silinir) | Hızlı, ama düğüme özel ve geçici |

:::{.callout-warning}
## Ev dizini ortamlar için değildir, scratch de yedek değildir
TRUBA'da `/arf/home` dizininin **yedeği yoktur** ve TRUBA kullanıcılardan conda/pip ortamlarını oraya
kurmamalarını ister (milyonlarca küçük dosya paralel dosya sistemini yorar). Ortamları, verileri ve
çalıştırmaları `/arf/scratch/$USER` altında tutun. Scratch'in (geçici çalışma alanı) de yedeği yoktur;
önemsediğiniz sonuçları kümenin dışına kopyalayın.
:::

**Sırada:** [2. bölüm](02_lightning_on_slurm.ipynb), `srun`'ın Python sürecinize gerçekte ne verdiğine
ve Lightning'in bunu nasıl dağıtık eğitime dönüştürdüğüne bakıyor.
