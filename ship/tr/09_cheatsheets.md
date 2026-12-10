---
title: 9. Küme hızlı başvuru kartları
description: TRUBA ve UHeM, her biri tek sayfada
en-source: ship/09_cheatsheets.md
en-sha256: ad00707f7caef118
---

## TRUBA (ULAKBİM): ARF, `kolyoz-cuda`

*Durum: betikler **2026-12-09'da TRUBA'da doğrulandı**: kurulum, sağlamlık testi (sanity check),
InfiniBand üzerinden 2×1 DDP ve yeniden kuyruğa alma (requeue) (işler 1694059–1694157; bkz.
`docs/VERIFY.md`). ✔ ile işaretli bilgiler 2026-12-08'de kümede kontrol edildi. Geri kalanı
[docs.truba.gov.tr](https://docs.truba.gov.tr) kaynaklıdır. Betikler kısa işlerle doğrulandı; bkz.
`docs/VERIFY.md`.*

| | |
|---|---|
| Erişim | OpenVPN, ardından `ssh <user>@172.16.6.16`: **cuda-ui**, GPU kümesinin giriş düğümü (login node) ✔ |
| GPU bölümü (partition) | `kolyoz-cuda` ✔: 59 düğüm (node) ✔, 3 günlük süre sınırı ✔ |
| Düğümler | 4× H100 80GB (kolyoz1–24) ya da 4× H200 141GB (daha yeni düğümler); 64 çekirdek, 1 TB RAM, 4× NDR 200 Gb/s InfiniBand, `/tmp` altında ~7 TB NVMe |
| Hesap (account) / QoS | `-A tbag197` ✔ (laboratuvar hesabı; sizinki farklı olabilir), `--qos=normal` ✔ |
| Zorunlu | **GPU başına 16 CPU çekirdeği** ✔, **`-C H100` ya da `-C H200`** ✔, `--gres=gpu:N` (düğüm başına N ≤ 4) ✔ |
| Depolama | `/arf/home/$USER` (yedek yok ✔, ortam kurulmaz ✔); `/arf/scratch/$USER`: işler, günlükler, ortamlar, veriler. Belgelere göre her birinde 2 TB ve 500K dosya kotası var |
| Modüller ✔ | `lib/cuda/{11.8,12.4,12.6,13.0}`, `comp/python/3.12.0`, `comp/python/miniconda3`, `lib/openmpi/5.0.4-cuda-12.4`, `comp/gcc/{12.3.0,14.1.0}`. Bu şablon için gerekmez |
| Konteynerler | `apptainer`, `/usr/bin` altında ✔. Belgeler konteynerleri giriş düğümünde değil, bir hesaplama düğümünde oluşturmanızı ister |
| `uv` | Kurulu değil ✔: `setup_env.sh` onu scratch altına kurar |

```bash
# connect (VPN up)
ssh <user>@172.16.6.16
cd /arf/scratch/$USER && git clone https://github.com/TahaK/slurm-lightning && cd slurm-lightning

# one-time setup (Apptainer image + CIFAR-10), in a short GPU job as TRUBA asks
srun -p kolyoz-cuda -A tbag197 -N1 -n1 -c16 --gres=gpu:1 -C H100 -t 00:45:00 --pty bash scripts/truba/setup_env.sh

# jobs
sbatch scripts/truba/sanity.sbatch                                         # 1 × 1 check
sbatch -N 2 scripts/truba/sanity.sbatch                                    # 2 × 1 check
sbatch scripts/truba/train.sbatch                                          # 1 × 1 training
sbatch -N 2 --ntasks-per-node=4 --gres=gpu:4 scripts/truba/train.sbatch    # 2 × 4 = 8 H100s
sbatch -C H200 scripts/truba/train.sbatch                                  # H200 nodes instead

# monitoring
squeue --me ; squeue --me --start ; sacct -j <id> ; scancel <id>
sinfo -p kolyoz-cuda ; scontrol show partition kolyoz-cuda
bash scripts/truba/interactive.sh                                          # 30 min GPU shell
```

:::{.callout-warning}
## `/arf` üzerinde pip/conda
TRUBA'nın Python kılavuzu, kullanıcılardan `/arf` altında hiçbir yere conda ya da pip ortamı
kurmamalarını ister (milyonlarca küçük dosya dosya sistemini yavaşlatır). Bunun yerine merkezî
`comp/python/ai-tools-kolyoz-1.0` modülünü ya da bir konteyneri önerir. Bu yüzden bu şablon varsayılan
olarak scratch üzerinde bir **Apptainer imajı** kullanır. `SL_ENV_MODE=venv` seçeneği hızlı denemeler
içindir; onu scratch'te tutun ve işiniz bitince silin.
:::

Kaynaklar: [ARF-ACC bağlantısı](https://docs.truba.gov.tr/1-kaynaklar/arf_acc/arf_acc_baglanti.html),
[ARF-ACC kuyrukları](https://docs.truba.gov.tr/1-kaynaklar/arf_acc/arf_acc_kuyruk_bilgisi.html),
[GPU kılavuzu](https://docs.truba.gov.tr/2-temel_bilgiler/gpu.html),
[ARF depolama](https://docs.truba.gov.tr/1-kaynaklar/arf/arf_depolama_kaynaklari.html),
[Python](https://docs.truba.gov.tr/2-temel_bilgiler/uygulamalar/Python/python.html),
[konteynerler](https://docs.truba.gov.tr/2-temel_bilgiler/konteyner_kullanimi.html),
[dağıtık PyTorch eğitimi](https://docs.truba.gov.tr/3-egitim_seminerler/pytorch/dist.html).

## UHeM (İTÜ): Altay (isteğe bağlı, planlanıyor)

*Durum: **doğrulanmamış.** Aşağıdaki her şey UHeM'in herkese açık wiki'sinden alınmıştır (Aralık
2026'da okundu). Betikler, hesap beklendiği için henüz Altay'da çalıştırılmadı. Her değeri bir başlangıç
noktası olarak görün ve gösterilen komutlarla kontrol edin.*

| | |
|---|---|
| Erişim | UHeM VPN, ardından `ssh <user>@altay.uhem.itu.edu.tr` (VPN kılavuzunda `10.128.2.40` da geçiyor). Sarıyer 2026-08-01'de kullanımdan kaldırıldı |
| GPU bölümleri | `a100q`: 30 düğüm, **1× A100 80GB PCIe**, 64 çekirdek (Xeon 8362), 512 GB, 200 Gb/s InfiniBand, 10 günlük süre sınırı. `a100x4q`: 10 düğüm, **4× A100 80GB NVLink**, 64 çekirdek (EPYC 7543), 1 TB |
| Kaynak tahsisi | Tam düğümler: her düğümün 64 çekirdeğinin tamamı için ücretlendirilirsiniz; UHeM'in kendi örnekleri düğüm başına `-n 64` kullanır |
| Hesap | `-A <project>`; kendi projelerinizi `projelerim` ile listeleyin (sınırları ve disk kullanımını da gösterir). Eski ders projesi `oee001` idi. `bosmakinalar` boş düğümleri gösterir |
| Depolama | `/ari/users/$USER` (paylaşımlı); a100 düğümlerinde `/YEREL`: hızlı yerel disk, **iş bitince silinir**, düğüme özel |
| Modüller | `module avail` ile kontrol edin. Önceki şablon `cuda/cuda-12.1-a100q` ve `ANACONDA/Anaconda3-2023.03-python-3.9` kullanıyordu (Sarıyer dönemi). Bu şablonun onlara ihtiyacı yok |
| Konteynerler | Wiki'de belgelenmemiş: `which apptainer singularity` ile kontrol edin |
| Fazla iş parçacığı (oversubscription) | Bir iş çekirdek sayısından fazla iş parçacığı çalıştırırsa UHeM size e-posta gönderir. `OMP_NUM_THREADS=1` ayarını koruyun (`env.sh` içinde ayarlı) |

```bash
# connect (UHeM VPN up)
ssh <user>@altay.uhem.itu.edu.tr
projelerim                                   # your project name(s) -> use as -A
module avail 2>&1 | grep -iE "cuda|python|anaconda|apptainer|singularity"
sinfo -s ; bosmakinalar

cd /ari/users/$USER && git clone https://github.com/TahaK/slurm-lightning && cd slurm-lightning
bash scripts/uhem/setup_env.sh               # uv venv + CIFAR-10, on the login node
sbatch -A <project> scripts/uhem/sanity.sbatch
sbatch -A <project> -N 2 scripts/uhem/train.sbatch
```

İlk girişte netleştirilmesi gereken açık sorular (lütfen sonuçları deponun issue'larında bildirin):

1. Altay, `a100q` üzerinde `--ntasks-per-node=1 --cpus-per-task=64` isteğini kabul ediyor mu, yoksa
   istek düğüm başına `-n 64` olarak mı yazılmalı? İkincisiyse `#SBATCH -n 64` kullanın ve işi
   `srun --ntasks-per-node=1 --cpus-per-task=64 ...` ile başlatın. Bu durumda `$SLURM_NTASKS_PER_NODE`
   64 olacağından `--trainer.devices=1` değerini açıkça verin.
2. `--gres=gpu:1` zorunlu mu, yoksa bölüm bunu zaten ima ediyor mu?
3. Hesaplama düğümlerinde internet var mı, `apptainer` kurulu mu?
4. NCCL, a100q düğümleri arasında InfiniBand'i seçiyor mu (`NCCL_DEBUG=INFO`, bkz. [5. bölüm](05_multinode.ipynb))?

Kaynaklar: [Altay kullanıcı kılavuzu](https://wiki.uhem.itu.edu.tr/w/index.php?title=Altay_sistemine_i%C5%9F_vermek),
[Sarıyer kılavuzu (hâlâ en kapsamlısı)](https://wiki.uhem.itu.edu.tr/w/index.php/Sar%C4%B1yer_sistemine_i%C5%9F_vermek),
[giriş sunucuları](https://wiki.uhem.itu.edu.tr/w/index.php?title=Login_Sunucular%C4%B1na_Eri%C5%9Fim_K%C4%B1lavuzu),
[VPN](https://wiki.uhem.itu.edu.tr/w/index.php?title=VPN_Kullan%C4%B1m_K%C4%B1lavuzu),
[sbatch hataları](https://wiki.uhem.itu.edu.tr/w/index.php?title=Sbatch_hata_mesajlar%C4%B1).

## Tek kartta Slurm komutları

| Görev | Komut |
|---|---|
| İş göndermek | `sbatch script.sbatch [args for the script]` |
| Bir başlık satırını geçersiz kılmak | `sbatch -N 2 --time=02:00:00 script.sbatch` |
| İşleriniz / başlama tahmini | `squeue --me` / `squeue --me --start` |
| İptal | `scancel <id>`; tüm işleriniz: `scancel --me` |
| Çalıştıktan sonra | `sacct -j <id> --format=JobID,State,ExitCode,Elapsed,MaxRSS,NodeList` |
| Verimlilik | `seff <id>` |
| Bir iş hakkında her şey | `scontrol show job <id>` |
| Bölümler ve düğümler | `sinfo -s`, `sinfo -p <partition> -N -l` |
| Hesaplarınız ve QoS | `sacctmgr show assoc user=$USER format=account,partition,qos` |
| Etkileşimli GPU kabuğu | `srun --job-name=interactive -p <part> -A <acct> -N1 -n1 -c16 --gres=gpu:1 -t 00:30:00 --pty bash` |

| Değişken (iş içinde) | Anlamı |
|---|---|
| `SLURM_JOB_ID`, `SLURM_JOB_NAME` | iş numarası / adı |
| `SLURM_NNODES`, `SLURM_JOB_NODELIST` | düğüm sayısı / düğüm adları (`kolyoz[07,31]`) |
| `SLURM_NTASKS`, `SLURM_NTASKS_PER_NODE` | dünya boyutu (world size) / düğüm başına süreç |
| `SLURM_PROCID`, `SLURM_LOCALID`, `SLURM_NODEID` | genel rank / yerel rank / düğüm rank'i (görev başına, `srun` tarafından ayarlanır) |
| `SLURM_CPUS_PER_TASK`, `SLURM_GPUS_ON_NODE` | görev başına çekirdek / bu düğümdeki GPU'lar |
| `SLURM_SUBMIT_DIR` | `sbatch` komutunu çalıştırdığınız dizin |
| `SLURM_RESTART_COUNT` | bu işin kaç kez yeniden kuyruğa alındığı |
