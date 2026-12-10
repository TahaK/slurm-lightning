---
title: 8. Hata ayıklama ve hata dizini
description: Bir hata ayıklama rutini, ardından gerçekten karşılaşacağınız hatalar için belirti → neden → çözüm
en-source: ship/08_debugging.md
en-sha256: d8fa547f0b78d44c
---

## Sorunların çoğunu bulan bir rutin

1. **Slurm günlüğünün (log) tamamını okuyun**, yalnızca sonunu değil: `less slurm-<name>-<jobid>.out`.
   Birden fazla rank varsa genellikle ilk hata asıl hatadır, geri kalanlar onun sonuçlarıdır.
2. **Slurm'e ne olduğunu sorun**:
   `sacct -j <jobid> --format=JobID,JobName,State,ExitCode,Elapsed,NodeList,MaxRSS`.
   `State` değerinin `TIMEOUT`, `OUT_OF_MEMORY`, `FAILED`, `NODE_FAIL` ya da `CANCELLED` olması bile
   olasılıkları epey daraltır.
3. **Sağlamlık testini (sanity check) aynı şekille çalıştırın** (`sbatch -N 2 scripts/truba/sanity.sbatch`).
   Test başarısız olursa sorun modelinizde değil, ortamda ya da ağdadır.
4. **Küçültün**: 1 düğüm (node) × 1 GPU, `--config configs/short_gpu.yaml`. Orada çalışıyor mu?
5. **Slurm mantığını dizüstü bilgisayarınızda yeniden üretin**: `python -m slurm_lightning.fake_srun ...`
   ([2. bölüm](02_lightning_on_slurm.ipynb)).
6. **Bir GPU düğümünde kabuk açın** (`bash scripts/truba/interactive.sh`) ve `nvidia-smi`,
   `python -c "import torch; print(torch.cuda.is_available())"` gibi komutlarla inceleyin.

Çok düğümlü işlerde takılmalar için `sbatch`'ten önce `NCCL_DEBUG=INFO` değişkenini export edin. NCCL
böylece her rank'in hangi ağ arayüzünü ve aktarım yöntemini seçtiğini ve nerede durduğunu günlüğe yazar.

## Hata dizini

Belirtinizi bulun; her satır nedeni çözümle eşleştirir. Mesajlar Lightning/PyTorch/Slurm'ün yazdığı
şekliyle, İngilizce olarak alıntılanmıştır; böylece günlükte arayabilirsiniz. Kümeye özgü mesajlar,
tam metni yakalayamadığımız yerlerde kendi sözlerimizle aktarılmıştır.

### İş gönderme ve zamanlama

| Belirti | Neden | Çözüm |
|---|---|---|
| `sbatch: error: Batch job submission failed: Invalid account or account/partition combination specified` | `--account` yanlış ya da hesap (account) o bölümü (partition) kullanamıyor | `sacctmgr show assoc user=$USER format=account,partition,qos` ile kontrol edin; UHeM'de `projelerim` çalıştırın |
| TRUBA işi reddediyor ve GPU başına CPU sayısından ya da GPU türünden söz ediyor | `kolyoz-cuda` GPU başına 16 çekirdek ve açıkça belirtilmiş bir `-C H100`/`-C H200` ister | GPU başına bir görevle `--cpus-per-task=16` kullanın; `--constraint` belirtin |
| `sbatch: error: ... Disk quota exceeded` | Ev dizini/proje kotası dolu (UHeM bunu gönderim anında kontrol eder) | Eski `runs/` dizinlerini ve önbellekleri (`~/.cache`, Apptainer önbelleği) temizleyin; kotanızı kontrol edin |
| İş `Priority` ya da `Resources` nedeniyle `PD` durumunda kalıyor | Normal kuyruk (queue) beklemesi | Daha kısa `--time`, daha küçük şekil; tahmini başlangıç için `squeue --me --start` |
| Neden `QOSMaxGRESPerUser`, `AssocGrpGRES`, `QOSMaxJobsPerUserLimit` | Kullanıcı/hesap başına bir sınıra takıldınız | Diğer işlerinizin bitmesini bekleyin ya da daha az GPU isteyin |
| Neden `ReqNodeNotAvail` / `PartitionTimeLimit` | Düğümler kapalı/rezerve ya da `--time` bölümün üst sınırından büyük | `sinfo -p <partition>` ile kontrol edin; `--time` değerini düşürün (kolyoz-cuda: 3 gün) |
| Giriş düğümündeki süreciniz sonlandırılıyor | Giriş düğümlerinde kullanıcı süreçleri için CPU/bellek/süre sınırları vardır | Bunu bir iş olarak çalıştırın (`sbatch` ya da `interactive.sh`) |

### Başlatma ve buluşma noktası (rendezvous)

| Belirti | Neden | Çözüm |
|---|---|---|
| İş `Initializing distributed: GLOBAL_RANK: 0, MEMBER: 1/N` yazıyor ve süre sınırına kadar takılı kalıyor | Rank'lerin hepsi hiç başlamadı: `srun` olmadan `python`, ya da Trainer'ın beklediğinden az görevle `srun` | `srun` ile başlatın; `$SLURM_NNODES`/`$SLURM_NTASKS_PER_NODE` değerlerini aktaran depo betiklerini kullanın |
| Uyarı: `The srun command is available on your system but is not used` | Yukarıdakiyle aynı | Komutun başına `srun` ekleyin |
| `ValueError: You set devices=1 in Lightning, but the number of tasks per node configured in SLURM --ntasks-per-node=4 does not match` | Trainer ile sbatch uyuşmuyor | `--trainer.devices=$SLURM_NTASKS_PER_NODE` (betikler bunu yapar) |
| `ValueError: You set num_nodes=1 in Lightning, but the number of nodes configured in SLURM --nodes=2 does not match` | Aynısı, düğümler için | `--trainer.num_nodes=$SLURM_NNODES` |
| `RuntimeError: You set --ntasks=8 in your SLURM bash script, but this variable is not supported` | `--ntasks-per-node` olmadan `--ntasks` | `--nodes` + `--ntasks-per-node` kullanın |
| Bir `srun --pty bash` kabuğunda `python train.py` daha büyük bir işin tek bir rank'i gibi davranıyor | Lightning `SLURM_NTASKS` değişkenini görüyor ve `srun` ile başlatıldığını varsayıyor | Kabuğu `--job-name=interactive` ile başlatın (`scripts/*/interactive.sh` bunu yapar) |
| Ana portta (master port) `RuntimeError: ... EADDRINUSE` / `address already in use` | Aynı düğümdeki başka bir iş aynı portu aldı (iş numaralarının son 4 hanesi aynı) | `sbatch`'ten önce `export MASTER_PORT=<free port>` |
| `ModuleNotFoundError: No module named 'slurm_lightning'` | İş deponun kök dizininden başlatılmadı, bu yüzden `env.sh` yanlış `PYTHONPATH` ayarladı | `sbatch`'ten önce deponun kök dizinine `cd` yapın (betikler `cd $SLURM_SUBMIT_DIR` yapar) |

### GPU'lar, CUDA ve NCCL

| Belirti | Neden | Çözüm |
|---|---|---|
| İş içinde `torch.cuda.is_available()` değeri `False` | `--gres=gpu:N` yok; ya da `--nv` olmadan `apptainer exec` | GPU isteyin; `--nv` seçeneğini koruyun (`env.sh` içinde) |
| `The NVIDIA driver on your system is too old` / `CUDA driver version is insufficient` | PyTorch, düğümün sürücüsünden daha yeni bir CUDA için derlenmiş | `versions.sh` içindeki cu126 wheel'lerini/imajını kullanın (sürücü ≥ 525); `nvidia-smi` ile kontrol edin |
| `CUDA error: no kernel image is available for execution on the device` | PyTorch derlemesinde GPU'nuzun mimarisi yok (H100/H200 üzerinde eski derlemeler) | Güncel bir PyTorch kullanın (CUDA 12 ile ≥ 2.x) |
| `undefined symbol` / `libcudnn` yükleme hataları | `module load cuda`, başka CUDA kütüphanelerini PyTorch'unkilerin önüne koyuyor | PyTorch işleri için CUDA modülü yüklemeyin; `module purge` |
| Tüm rank'ler GPU 0'ı kullanıyor; bellek taşması (OOM) yalnızca GPU 0'da | Kendi kodunuz rank'in cihazını kullanmak yerine `.to("cuda")` yapıyor | Lightning içinde `self.device` kullanın; başka yerlerde `torch.cuda.set_device(int(os.environ["SLURM_LOCALID"]))` |
| `torch.distributed.DistBackendError: NCCL error ... unhandled system error` ya da `remote process exited` | Bir rank öldü (OOM, istisna) ya da bir ağ sorunu var | Günlükteki **ilk** traceback'i bulun (herhangi bir rank'te); sağlamlık testini `NCCL_DEBUG=INFO` ile yeniden çalıştırın |
| ~10–30 dk sonra `Watchdog caught collective operation timeout` | Rank'ler adım dışı: biri, diğerlerinin hiç ulaşmadığı bir kolektif işlemde bekliyor (rank'e bağlı bir `if`, dengesiz veri, takılmış bir dataloader) | Her rank'in aynı kolektif işlemleri çalıştırmasını sağlayın; `sync_dist=True` yalnızca tüm rank'lerin çalıştırdığı kodda; rank başına `limit_*_batches` değerlerini kontrol edin |
| Çok düğümlü eğitim çalışıyor ama çok yavaş; `NCCL_DEBUG=INFO` çıktısında `NET/Socket` görünüyor | NCCL InfiniBand'i kullanamıyor (`libibverbs` olmayan konteyner) ya da Ethernet'i seçiyor | Deponun Apptainer imajını (IB kütüphanelerini kurar) ya da venv'i kullanın; `NCCL_SOCKET_IFNAME` ayarlayın |
| `NCCL WARN ... Connect to <ip> failed: No route to host` | Başlangıç bağlantısı için yanlış arayüz (docker0, bir yönetim ağ kartı) | `export NCCL_SOCKET_IFNAME=ib0` (ya da `^lo,docker0`) ve yeniden deneyin |

### Veri ve bellek

| Belirti | Neden | Çözüm |
|---|---|---|
| `FileNotFoundError: CIFAR-10 not found under ...` | Veri kümesi indirilmemiş; hesaplama düğümlerinde internet yok | Giriş düğümünde `sl-download --data-dir $SL_DATA_DIR` (`setup_env.sh` bunu yapar) |
| Bir iş `prepare_data`/indirme adımında "takılıyor", sonra süre aşımına uğruyor | Kod bir hesaplama düğümünden indirme yapmaya çalıştı | Giriş düğümünde indirin; işlerde `download=True` kullanmayın |
| `slurmstepd: error: Detected 1 oom_kill event` / `State=OUT_OF_MEMORY` | Ana makine RAM sınırı (GPU değil): çok fazla dataloader worker'ı, belleğe alınmış büyük veri kümesi | Daha az `--data.num_workers`, ya da `--mem`/`--mem-per-cpu` ile bellek isteyin |
| `CUDA out of memory` | GPU başına yığın (batch) çok büyük | `--data.batch_size` değerini düşürün, `bf16-mixed` kullanın, `accumulate_grad_batches` |
| `DataLoader worker ... is killed by signal: Bus error` | Paylaşımlı bellek (`/dev/shm`) worker'lar arası iletişim için çok küçük | Daha az worker; daha küçük yığınlar; `/dev/shm` için yöneticilere danışın |
| GPU kullanımı düşük, epok yavaş | Darboğaz veri giriş hattı, ya da paylaşımlı dosya sisteminde çok sayıda küçük dosya var | Daha fazla worker (`--cpus-per-task` ile eşleştirin), veriyi parçalara (shard) paketleyin, düğümün yerel diskine kopyalayın |
| Çok sayıda rank ile ilk adımdan önce dakikalar geçiyor | Paylaşımlı dosya sistemindeki bir venv'den binlerce Python dosyası içe aktarılıyor | Apptainer imajını kullanın (tek bir dosya) |

### Süre sınırları, kontrol noktaları ve yeniden kuyruğa alma

| Belirti | Neden | Çözüm |
|---|---|---|
| `State=TIMEOUT` ve hiç `hpc_ckpt_*.ckpt` yok | `--signal` yok ya da sinyal süre sınırına çok yakın | `#SBATCH --signal=B:USR1@120`; büyük modeller için daha fazla ön süre |
| Günlükte `USR1: time limit is close` var ama yeniden kuyruğa alma (requeue) yok | Kümede yeniden kuyruğa alma kapalı ya da `--requeue` eksik | `--requeue` ekleyin; aksi halde `--ckpt_path=runs/<job>/hpc_ckpt_N.ckpt` ile yeniden gönderin |
| Yeni bir iş, ilgisiz eski bir kontrol noktasından (checkpoint) devam ediyor | Birkaç iş, `hpc_ckpt_*` içeren aynı `default_root_dir` dizinini paylaşıyor | `default_root_dir=runs/<name>-<jobid>` olarak tutun (betikler bunu yapar) |
| Yeniden kuyruğa alınan iş sıfırdan başlıyor | `default_root_dir` çalıştırmalar arasında değişti (ör. bir zaman damgası içeriyor) | Yalnızca `$SLURM_JOB_ID`'ye bağlı olmasını sağlayın |
| `/bin/sh: 1: scontrol: not found` + `Requeuing SLURM job ... failed with error code 127` | Lightning'in kendi yeniden kuyruğa alma denemesi, `scontrol`'ün bulunmadığı konteynerin içinde çalışıyor | Düzeltilecek bir şey yok: Apptainer ile beklenen bir durum. Batch kabuğu birkaç saniye sonra işi yeniden kuyruğa alır (`requeueing job ...`). TRUBA'da 1694157 numaralı işte görüldü |

### Ortam kurulumu

| Belirti | Neden | Çözüm |
|---|---|---|
| `FATAL: could not use fakeroot: no mapping entry found in /etc/subuid` | Kullanıcınız için fakeroot etkin değil | Yöneticilere başvurun, `.sif` dosyasını başka bir yerde derleyip kopyalayın ya da `SL_ENV_MODE=venv` kullanın |
| `apptainer build` katmanları indirirken başarısız oluyor | Düğümde internet yok | `setup_env.sh` betiğini bunun yerine giriş düğümünde (cuda-ui) çalıştırın |
| Kurulum sırasında ev dizini ya da scratch kotası doluyor | `~/.cache` ya da `~/.apptainer` içindeki Apptainer/uv önbellekleri | `setup_env.sh` önbellekleri scratch'e koyar; `apptainer cache clean`, `uv cache clean` |
| Slurm günlüğü yüzlerce MB | İlerleme çubuğu güncellemeleri dosyaya yazılıyor | `enable_progress_bar: false` (burada varsayılan) |

Burada olmayan bir şeyle karşılaşırsanız ekleyin. Kaynak dosya depoda `ship/08_debugging.md`
(Türkçesi `ship/tr/08_debugging.md`).
