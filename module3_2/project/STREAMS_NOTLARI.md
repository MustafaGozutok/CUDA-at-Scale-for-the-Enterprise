# CUDA Streams & Events — Kavramsal Notlar

Bu doküman, `streams.cu` ödevindeki üç fonksiyonun (`runStreamsFullAsync`,
`runStreamsBlockingKernel2StreamsNaive`, `runStreamsBlockingKernel2StreamsOptimal`)
ardındaki kavramları ve ölçüm sonuçlarının neden sezgiye ters göründüğünü açıklar.

Örnek ölçüm:

```
[FullAsync] device pipeline elapsed: 0.631 ms   <- en yavaş (4 stream!)
[Naive]     device pipeline elapsed: 0.407 ms
[Optimal]   device pipeline elapsed: 0.377 ms   <- en hızlı (2 stream)
```

> Sezgi: "4 stream'li FullAsync en hızlı olmalı." **Gerçek: olmadı.** Aşağıda nedeni var.

---

## 1. Stream nedir?

Bir **CUDA stream**, GPU'ya gönderilen işlerin (kernel launch, `memcpy`, event)
sıraya girdiği bir **kuyruktur (FIFO)**.

- **Aynı stream içindeki işler her zaman sırayla** çalışır. Biri bitmeden sonraki başlamaz.
- **Farklı stream'lerdeki işler birbirine göre asenkrondur** → donanım uygunsa
  **aynı anda (overlap)** çalışabilirler.

Stream belirtmezsen her şey **default stream (stream 0)**'a gider; bu da çoğu
işlemi senkron hale getirir. Asenkronluk için:
- Kendi stream'lerini oluştur (`cudaStreamCreate`),
- Kopyalarda `cudaMemcpyAsync` + **pinned (page-locked) host belleği** kullan
  (`cudaHostAlloc` — bu kodda zaten var),
- Kernel'i `<<<grid, block, 0, stream>>>` ile o stream'e gönder.

Önemli: stream çağrıları **host'u bloklamaz**. `kernelA1<<<...>>>()` satırı GPU'ya
"bunu yap" emrini bırakır ve **hemen geri döner**; host kod akmaya devam eder.

## 2. Event nedir?

Bir **CUDA event**, bir stream'in akışına konulan **zaman damgası / işaretçidir**.
Üç temel işi var:

1. **Stream'ler arası bağımlılık kurmak** (host'u bloklamadan):
   - `cudaEventRecord(e, streamX)` → streamX'teki bu noktaya bir işaret koyar.
   - `cudaStreamWaitEvent(streamY, e, 0)` → streamY'ye "e tetiklenene kadar bekle"
     dedirtir. Bu bekleme **GPU tarafında** olur; CPU akmaya devam eder.

2. **Süre ölçmek**:
   - `cudaEventElapsedTime(&ms, start, stop)` → iki event arası GPU süresini verir.
   - (Bu kodda `elapsed` değerleri böyle ölçülüyor.)

3. **Host'u senkronlamak (gerektiğinde)**:
   - `cudaEventSynchronize(e)` → CPU, e tetiklenene kadar **bloklanır**.
   - Bu kodda B1 bittikten sonra A2'yi tutmak için kullanılan **tek** host-bekleme
     noktası budur.

## 3. Senkron vs Asenkron — tek cümlede fark

| | Host (CPU) davranışı | Eşzamanlılık |
|---|---|---|
| **Senkron** (`cudaMemcpy`, `cudaDeviceSynchronize`) | İş bitene kadar **bekler** | Yok — her şey seri |
| **Asenkron** (`...Async`, `cudaStreamWaitEvent`) | Emri bırakır, **beklemez** | Bağımsız işler **örtüşebilir** |

---

## 4. Bu ödevdeki üç yapının karşılaştırması

Dört kernel **tek bir veri tamponu** üzerinde bir **bağımlılık zinciri** oluşturuyor:

```
A1 (+x1)  ->  B1 (×2)  ->  A2 (−x2)  ->  B2 (÷2)
```

Her aşama bir öncekinin **çıktısını** kullanıyor. Bu kritik bir nokta — birazdan
göreceğiz.

| Yapı | Stream | Bağımlılık nasıl kuruluyor | Host-bekleme |
|------|--------|----------------------------|--------------|
| **FullAsync** | 4 (her kernel ayrı) | `cudaStreamWaitEvent` (3 event) | Sadece B1→A2 arası |
| **Naive** | 2 | Her işlemden sonra `cudaDeviceSynchronize()` | **Her adımda** (aşırı) |
| **Optimal** | 2 | `cudaStreamWaitEvent` (event'ler) | Sadece B1→A2 arası |

- **Naive** = senkronizasyonun aşırı uca taşınması. Stream oluşturmuş olsak bile her
  adımda tüm cihazı durdurduğumuz için hiçbir örtüşme olamaz — "bloklayan" davranış
  tam olarak budur.
- **Optimal** = bağımlılıklar event'lerle ifade edilir, host yalnızca *mecbur*
  kalınca bloklanır. Geri kalan her şey asenkrondur.
- **FullAsync** = her kernel ayrı stream'de, event'lerle zincirlenir; teorik olarak
  "en asenkron" olan.

---

## 5. Neden FullAsync (4 stream) en yavaş çıktı?

Çünkü **bu iş yükünde paralelleştirilecek hiçbir şey yok.**

### a) Bağımlılık zinciri eşzamanlılığı imkânsız kılıyor
B1, A1'in sonucunu okur; A2, B1'inkini okur... Aşamalar **mecburen sırayla**
çalışmak zorunda. Kaç stream açarsan aç, donanım yine bunları **arka arkaya**
yürütür. 4 stream açmak, 4 farklı kuyruğa tek bir seri zinciri dağıtmak demektir —
**hiçbir overlap kazancı yok.**

> Kural: **Stream'ler ancak BİRBİRİNDEN BAĞIMSIZ iş varsa hızlandırır.**
> Seri bir bağımlılık zinciri için fazladan stream = boşa ek yük.

### b) Fazladan stream/event = fazladan ek yük (overhead)
FullAsync; 4 `cudaStreamCreate` + daha fazla event + her aşamada
`cudaStreamWaitEvent` (stream'ler arası semafor beklemesi) yapıyor. Stream-içi
örtük sıralama (Optimal/Naive'deki gibi) bu cross-stream beklemelerden **daha
ucuz**. Yani 4 stream burada işi **yavaşlatan** ek yük getiriyor.

### c) Ölçüm "hesaplama"yı değil, "ek yükü" ölçüyor
İş yükü çok küçük: **255 eleman, 1 blok, 256 thread**. Kernel'lerin gerçek
hesabı mikrosaniyeler sürer. Ölçülen 0.3–0.6 ms'nin neredeyse tamamı launch
overhead + senkronizasyon ek yüküdür, gerçek compute değil. Bu yüzden "en çok
senkronizasyon primitifi olan" yapı "en yavaş" görünür.


### Özet
> FullAsync'in yavaşlığı "4 stream kötü" demek değildir; **"bu probleme stream
> paralelliği uymuyor + ilk çalışan warm-up bedelini ödüyor + ölçüm overhead'e
> boğulmuş"** demektir.

---

## 6. Peki bu ödevden sonra HANGİ yapı en mantıklı?

İki ayrı durumu ayırmak gerekir:

### Durum 1 — Tek bir veriyi seri zincirden geçirmek (bu ödevdeki gibi)
En mantıklısı: **tek stream**. Aşamalar zaten seri olduğundan stream-içi örtük
sıralama bedavadır; event/cross-stream gerekmez. Optimal'in tek stream'e
indirgenmiş hali en yalın ve en hızlı olandır.

### Durum 2 — Asıl kazanç: veriyi parçalara böl (chunking / pipelining)
Stream'ler **bağımsız iş** olduğunda parlar. Diziyi N parçaya böl, **her parçayı
ayrı bir stream'e** ver. Her stream kendi içinde tüm zinciri seri yapar; ama
**farklı parçaların kopyaları ve hesapları birbiriyle örtüşür**:

```
stream0:  H2D(c0) → A1 B1 A2 B2 (c0) → D2H(c0)
stream1:        H2D(c1) → A1 B1 A2 B2 (c1) → D2H(c1)
stream2:              H2D(c2) → A1 B1 A2 B2 (c2) → D2H(c2)
              ^ c1'in kopyası, c0'ın hesabıyla AYNI ANDA olur  → işte kazanç burada
```

Bu klasik "copy/compute overlap" desenidir. Taslak:

```cpp
const int NSTREAMS = 4;
cudaStream_t st[NSTREAMS];
for (int i = 0; i < NSTREAMS; i++) cudaStreamCreate(&st[i]);

int chunk = (num_elements + NSTREAMS - 1) / NSTREAMS;
for (int i = 0; i < NSTREAMS; i++) {
    int off = i * chunk;
    int n   = min(chunk, num_elements - off);
    if (n <= 0) break;
    cudaMemcpyAsync(d + off, h + off, n*sizeof(float), cudaMemcpyHostToDevice, st[i]);
    kernelA1<<<g, b, 0, st[i]>>>(d + off, n, x1);   // aynı stream → örtük sıra
    kernelB1<<<g, b, 0, st[i]>>>(d + off, n);
    kernelA2<<<g, b, 0, st[i]>>>(d + off, n, x2);
    kernelB2<<<g, b, 0, st[i]>>>(d + off, n);
    cudaMemcpyAsync(h + off, d + off, n*sizeof(float), cudaMemcpyDeviceToHost, st[i]);
}
cudaDeviceSynchronize();
```

> Bu desende fazladan stream **gerçekten** hızlandırır — çünkü artık örtüşecek
> bağımsız iş (farklı parçalar) vardır. Ama yine de stream sayısının bir doyma
> noktası vardır (kopya motoru sayısı, SM doluluğu vb.); genelde 2–8 arası denenir.

### Pratik kurallar (çıkarımlar)
1. **Önce bağımlılığı analiz et.** Bağımsız iş yoksa stream sayısını artırmak
   anlamsızdır.
2. **Senkronizasyonu minimumda tut.** `cudaDeviceSynchronize`'ı (Naive'deki gibi)
   her adımda kullanma; yalnızca gerçekten gerektiğinde.
3. **Bağımlılığı event ile ifade et**, host'u bloklamak yerine
   (`cudaStreamWaitEvent`).
4. **Overlap için pinned bellek + `...Async` kopya** şart.
5. **Doğru ölç:** warm-up turunu at, birden çok tekrarın ortalamasını al, ilk
   çalışan fonksiyona haksızlık etme.
6. **İş yükü küçükse** (bu ödevdeki gibi) tüm farklar ölçüm gürültüsüdür — büyük
   veride/gerçek yükte ölçüm yap.

---

## TL;DR
- **Stream** = işlerin sıraya girdiği kuyruk; farklı stream'ler örtüşebilir.
- **Event** = stream akışına konan işaret; bağımlılık kurar (host'u bloklamadan),
  süre ölçer, gerektiğinde host'u senkronlar.
- **FullAsync neden en yavaş?** Seri bağımlılık zinciri paralelliğe izin vermiyor +
  4 stream/event ek yük getiriyor + iş yükü çok küçük (ölçüm overhead'e boğulmuş) +
  ilk çalışan o olduğu için warm-up cezasını ödüyor.
- **En mantıklı yapı:** Seri zincir için tek stream; asıl hız için **veriyi parçalara
  bölüp her parçayı ayrı stream'de işleyerek kopya/hesap örtüşmesi** sağlamak.
