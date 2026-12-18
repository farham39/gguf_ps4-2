# PS4 LLM Studio 🖥️🤖

یک اپ هوش مصنوعی برای **PS4** (به‌صورت فایل `pkg`) که مثل LM Studio روی خود کنسول:

- فایل‌های **GGUF** را با **llama.cpp** روی CPU جگوار PS4 لود و اجرا می‌کند؛ برای مدل‌های سازگار، یک **موتور GPU بومی GCN** (فاز ۳ و ۴) هم دارد که وزن‌ها را در حافظه‌ی مستقیم PS4 نگه می‌دارد و matvec/RMSNorm/RoPE/add را با کرنل‌های از پیش کامپایل‌شده اجرا می‌کند
- یک وب‌سرور روی کنسول بالا می‌آورد: `http://<IP-پی‌اس۴>:1234`
- صفحه **چت‌بات فارسی و موبایل‌پسند** دارد؛ هر گوشی/لپ‌تاپی که به همان Wi‑Fi وصل باشد با مرورگر باز می‌کند و چت می‌کند
- یک **API سازگار با OpenAI** دارد (`/v1/models`، `/v1/chat/completions`، `/v1/completions`) تا LM Studio / Open WebUI / curl / هر برنامه‌ای به آن وصل شود
- امکان **آپلود مدل `.gguf` از خود صفحه وب** (از گوشی یا کامپیوتر) به حافظه PS4 را دارد

```
        گوشی / لپ‌تاپ (همان Wi‑Fi)
                 │  http://192.168.x.x:1234
                 ▼
   ┌──────────────────────────────────────┐
   │   PS4  ──  PS4LLM.pkg                │
   │  ┌────────────────────────────────┐  │
   │  │ httpd.c  (پورت 1234)           │  │
   │  │  ├─ web UI (داخل باینری)        │  │
   │  │  └─ /v1/*  OpenAI API          │  │
   │  ├────────────────────────────────┤  │
   │  │ api.c → backend.c (روتر موتور) │  │
   │  │  ├─ engine.cpp: llama.cpp CPU  │  │
   │  │  └─ gpu_engine.c: GCN (فاز ۳/۴)│  │
   │  └────────────────────────────────┘  │
   └──────────────────────────────────────┘
```

---

## ۱) همین حالا بدون هیچ نصبی تستش کن (روی همین کامپیوتر)

یک سرور دموی پایتون هست که **دقیقاً همان صفحه و همان API** را سرو می‌کند (فقط جواب‌ها ساختگی است):

```bash
python scripts/mock_server.py
```

- روی همین کامپیوتر: `http://localhost:1234`
- روی گوشی (همان Wi‑Fi): `http://<IP-کامپیوتر>:1234`
- تست API: `python scripts/smoke_test.py http://127.0.0.1:1234`

> همین الان این صفحه با مرورگر تست شده و چت استریمی، ذخیره‌سازی گفتگو، تنظیمات و ظاهر موبایل کار می‌کند.

---

## ۲) ساخت فایل `PS4LLM.pkg`

فایل نهایی: `build-ps4/dist/PS4LLM.pkg`

### گزینه A — GitHub Actions (بدون نصب هیچ ابزاری) ✅ پیشنهادی

1. کل این پوشه را در یک ریپازیتوری گیت‌هاب بگذارید (Push کنید).
2. تب **Actions** → ورک‌فلو **Build PS4 PKG** → **Run workflow**.
3. بعد از تمام شدن (حدود ۲۰–۴۰ دقیقه، بیشترش کامپایل llama.cpp است) از بخش **Artifacts** فایل `PS4LLM-pkg` را دانلود کنید (`PS4LLM.pkg`).

ورک‌فلو در `.github/workflows/build-ps4.yml` هست و خودش OpenOrbis Toolchain و llama.cpp را می‌گیرد و با `scripts/build_ps4.sh` پکیج را می‌سازد. نسخه‌ی llama.cpp روی کامیت تست‌شده‌ی `add4be32f486fccc6fa992d6bb8ea4c70cb37340` قفل (Pin) شده تا بیلدها تکرارپذیر باشند (کش Actions هم با همین کامیت کلید خورده است).

> نکته‌ی لینوکس (Ubuntu 24.04): ابزار `PkgTool.Core` تولچین روی .NET Core 3.0 است و به `libssl1.1` و `libicu66` نیاز دارد که در Ubuntu 24.04 نیستند. ورک‌فلو به‌صورت خودکار این دو کتابخانه را از مخزن Ubuntu 20.04 دانلود و در `LD_LIBRARY_PATH` قرار می‌دهد؛ اگر روی لینوکس محلی بیلد می‌کنید و خطای `Couldn't find a valid ICU package` یا `libssl.so.1.1` گرفتید، همین کار را دستی انجام دهید (جزئیات در بخش عیب‌یابی).

### گزینه B — لینوکس / WSL / مک

پیش‌نیازها: `clang`، `lld`، `cmake`، `make`، `python3`، `git` و ابزار [OpenOrbis-PS4-Toolchain](https://github.com/OpenOrbis/OpenOrbis-PS4-Toolchain/releases) (نسخه‌ی `toolchain-llvm-18.tar.gz` را دانلود و اکسترکت کنید).

```bash
export OO_PS4_TOOLCHAIN=/path/to/OpenOrbis-PS4-Toolchain
bash scripts/build_ps4.sh
```

اسکریپت این کارها را می‌کند:

1. `scripts/gen_assets.py` → صفحه وب را داخل باینری جاسازی می‌کند (`src/web_assets.c`)
2. `scripts/make_icon.py` → آیکون `pkg/sce_sys/icon0.png` را می‌سازد
3. `scripts/build_llama_ps4.sh` → llama.cpp را با CMake و تولچین PS4 (مثلث `cmake/ps4-toolchain.cmake`، معماری `btver2` = CPU جگوار PS4) به‌صورت کتابخانه‌های استاتیک می‌سازد
4. `make -f Makefile.ps4 pkg` → `eboot.bin` + `param.sfo` + `pkg.gp4` → **`PS4LLM.pkg`**

بیلد سریع و سبک (بدون llama.cpp، جواب‌ها آزمایشی — برای تست نصب و شبکه):

```bash
USE_LLAMA=0 bash scripts/build_ps4.sh
```

### گزینه C — ویندوز با MSYS2 / Git Bash

همان `toolchain-llvm-18.tar.gz` را اکسترکت کنید، LLVM (clang و lld) را نصب کنید، سپس در Git Bash / MSYS2:

```bash
export OO_PS4_TOOLCHAIN=/c/path/to/OpenOrbis-PS4-Toolchain
bash scripts/build_ps4.sh
```

> ✅ **وضعیت تست:** کل مسیر بیلد (تولید assets، کامپایل llama.cpp با CMake برای `btver2`، کامپایل و لینک پروژه، ساخت `eboot.bin`، `create-gp4`، `pkg_build` و اعتبارسنجی با `PkgTool.Core pkg_validate`) روی ویندوز با Git Bash + LLVM-MinGW Clang 18.1.8 + تولچین OpenOrbis v0.5.4 (`toolchain-llvm-18`) به‌صورت یک بیلد تمیز اجرا شد و `PS4LLM.pkg` با ۲۸/۲۸ بررسی موفق ساخته شد. لینک با اسکریپت لینک رسمی تولچین و [Makefile سمپل OpenOrbis](https://github.com/OpenOrbis/OpenOrbis-PS4-Toolchain/blob/master/samples/hello_world/Makefile) انجام می‌شود.

---

## ۳) نصب و اجرا روی PS4

1. PS4 باید **GoldHEN** (نسخه‌ی جدید) فعال داشته باشد.
2. `PS4LLM.pkg` را با FTP به `/data/` کنسول بریزید یا روی فلش USB بگذارید.
3. با **Package Installer** گلد‌هن (یا Debug Settings → Package Installer) نصبش کنید.
4. از منوی PS4 اپ **PS4 LLM Studio** را باز کنید (آیکون PS4 LLM).
5. صفحه تلویزیون یک متن ساده نشان می‌دهد (یا سیاه است) — مهم نیست. آدرس نمایش‌داده‌شده را ببینید:
   ```
   http://192.168.1.50:1234
   ```
6. گوشی/لپ‌تاپ را به **همان Wi‑Fi** وصل کنید و همان آدرس را در مرورگر باز کنید. 🎉

> اپ تا وقتی از آن خارج نشوید روشن می‌ماند. برای برگشتن به منو دکمه PS را بزنید (پروسه بسته می‌شود).

---

## ۴) مدل‌های GGUF

### روش ۱: از خود صفحه وب
در صفحه چت، بخش **«افزودن مدل»** → فایل `.gguf` را بکشید/انتخاب کنید. فایل مستقیم روی PS4 ذخیره می‌شود (پوشه `/data/models`) و در لیست مدل‌ها ظاهر می‌شود.

### روش ۲: FTP
فایل `.gguf` را در `/data/models/` کنسول کپی کنید (مثلاً با FileZilla روی پورت 2121 گلد‌هن). اپ این پوشه‌ها را می‌گردد:

```
/data/models   /data/ps4llm/models   /user/data/models   /mnt/usb0/models   /mnt/usb1/models   /app0/models
```

### چه مدلی مناسب PS4 است؟
PS4 فقط CPU دارد (۸ هسته‌ی ضعیف جگوار، حدود ۵ گیگ RAM قابل استفاده). پس:

| مدل | حجم تقریبی | وضعیت |
|---|---|---|
| **Qwen2.5-0.5B-Instruct** (Q4_K_M) | ~۴۰۰ مگابایت | ✅ پیشنهادی (فارسی را هم می‌فهمد) |
| **Llama-3.2-1B-Instruct** (Q4_K_M) | ~۸۰۰ مگابایت | ✅ قابل اجرا، کمی کندتر |
| **Qwen2.5-1.5B-Instruct** (Q4_K_M) | ~۱ گیگ | ⚠️ کند (چند توکن در ثانیه) |
| **TinyLlama-1.1B** (Q4_K_M) | ~۷۰۰ مگابایت | ✅ روان |
| مدل‌های ۷B به بالا | ۴+ گیگ | ❌ از RAM خارج است |

سرعت تقریبی روی PS4 برای مدل ۰.۵B حدود چند توکن در ثانیه است؛ صبور باشید. «حداکثر توکن» را در تنظیمات کم بگذارید (مثلاً ۲۵۶) و `ctx` را ۲۰۴۸ نگه دارید. برای سؤال‌های فارسی، مدل‌های Qwen2.5 بهترند. از GGUF نسخه‌ی «Instruct/Chat» (نه base) استفاده کنید تا قالب چت داشته باشد.

---

## ۵) API (سازگار با OpenAI)

آدرس پایه: `http://<IP-پی‌اس۴>:1234/v1`

| متد | مسیر | توضیح |
|---|---|---|
| GET | `/v1/models` | لیست مدل‌ها |
| POST | `/v1/chat/completions` | چت (پشتیبانی از `stream: true`) |
| POST | `/v1/completions` | تکمیل متن ساده |
| POST | `/api/chat` | سازگار با Ollama (NDJSON) |
| GET | `/health` | وضعیت و مدل لود‌شده |
| GET | `/api/models` | لیست مدل‌ها + حجم + کوانت + پوشه |
| GET | `/api/info` | IP، پورت، تعداد ترد، ctx، uptime |
| POST | `/api/load` | لود اجباری مدل: `{"model":"نام فایل.gguf"}` |
| POST | `/api/unload` | آزادکردن RAM |
| GET | `/api/gpu` (یا `/api/gpu/info`) | وضعیت runtime GPU، کرنل‌ها، حافظه‌ی مستقیم و نتیجه‌ی خودآزما |
| GET | `/api/gpu/plan?model=file.gguf` | تحلیل کامل GGUF و اینکه مدل با کرنل‌های فعلی GPU اجرا می‌شود یا نه |
| POST | `/api/gpu/selftest` | اجرای خودآزمای محاسباتی GPU (دو ارسال، بررسی نتیجه روی CPU) |
| POST | `/api/gpu/bench` | بنچمارک پیش‌پرکردن/تولید مدل فعلی: `{"prefill":16,"decode":8}` (فقط وقتی مدلی لود شده باشد) |
| POST | `/api/gpu/release` | آزادکردن حافظه‌ی مستقیم GPU (در صورت وجود مدل GPU فعال، ابتدا مدل را آزاد کنید) |
| POST | `/api/upload?name=file.gguf` | آپلود خام فایل GGUF (بدنه‌ی درخواست = خود فایل) |

پارامترهای پشتیبانی‌شده در چت: `model`، `messages`، `stream`، `temperature`، `top_p`، `top_k`، `min_p`، `max_tokens` (و `max_completion_tokens`)، `seed`.

```bash
# چت ساده
curl http://192.168.1.50:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-0.5b.gguf","messages":[{"role":"user","content":"سلام، خودت را معرفی کن"}],"max_tokens":128}'

# استریمی
curl -N http://192.168.1.50:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"یک شعر بگو"}],"stream":true}'

# لیست مدل‌ها
curl http://192.168.1.50:1234/v1/models

# آپلود مدل از کامپیوتر
curl -X POST --data-binary @my-model.gguf \
  "http://192.168.1.50:1234/api/upload?name=my-model.gguf"
```

در LM Studio (تب Developer / سرور محلی) یا Open WebUI یا هر کلاینتی که آدرس OpenAI می‌گیرد، Base URL را `http://<IP>:1234/v1` و API Key را هر چیزی (مثلاً `ps4`) بگذارید. مدل در هر درخواست با نامش انتخاب و در صورت نیاز به‌صورت خودکار لود/جایگزین می‌شود (فقط یک مدل هم‌زمان در RAM).

---

## ۶) تنظیمات

فایل `/data/ps4llm.conf` را بسازید (نمونه: `ps4llm.conf.sample`):

```ini
port=1234
threads=6
ctx=2048
engine=auto
# model=qwen2.5-0.5b-instruct-q4_k_m.gguf
# models_dir=/data/models
```

معنی `engine`:

| مقدار | رفتار |
|---|---|
| `auto` (پیش‌فرض) | اگر GPU در دسترس باشد و مدل طبق planner پشتیبانی شود روی GPU، وگرنه (یا در صورت شکست لود GPU) روی CPU با llama.cpp |
| `cpu` | همیشه llama.cpp روی CPU (هر GGUF دلخواه) |
| `gpu` | فقط GPU؛ اگر GPU در دسترس نباشد یا مدل پشتیبانی نشود، خطای واضح با دلیل planner می‌دهد (بدون fallback پنهانی) |

روی کامپیوتر همین متغیرها با محیط هم کار می‌کنند: `PS4LLM_PORT`، `PS4LLM_THREADS`، `PS4LLM_CTX`، `PS4LLM_ENGINE`، `PS4LLM_MODEL`، `PS4LLM_MODELS`. در بیلد دسکتاپ فایل `ps4llm.conf` کنار برنامه خوانده می‌شود و مدل‌ها از پوشه‌ی `models/` کنار برنامه.

> **وضعیت فاز ۳ و ۴ (استنتاج GPU + یکپارچگی تولید):**
> - **کرنل‌های GCN:** هفت کرنل GCN2 (Bonaire/gfx701) شامل `matvec` روی F32/F16/Q4_0/Q8_0، `rmsnorm`، `rope` و `add` (residual) از `src/gpu_kernels.cl` با Clang/Zig کامپایل و در `src/gpu_kernels_gen.h` جاسازی شده‌اند. runtime همان مسیر PM4/GNM فاز ۲ را برای dispatch این کرنل‌ها به کار می‌برد.
> - **حافظه و کوانت:** وزن‌ها در یک استخر مستقیم جدا از استخر خودآزما (بودجه‌ی ۳۵۸۴ MiB شامل وزن‌ها، فعال‌سازی‌ها و بافر فرمان) قرار می‌گیرند؛ KV cache و بافر scores attention در RAM میزبان می‌مانند. کوانت‌های دیگر (مثل K-quants) هنگام لود با dequantizer خود ggml به F16 تبدیل می‌شوند و تنسورهای یک‌بعدی (وزن‌های norm) همیشه F32 ذخیره می‌شوند.
> - **اجرای هیبریدی:** embedding lookup، RMSNorm، matvec، RoPE، add و projection/logits روی GPU (یا در شبیه‌سازی میزبان با پیاده‌سازی مرجع C) اجرا می‌شوند؛ attention/softmax و SiLU روی CPU و tokenizer/قالب چت/سمپلر (top_k → top_p → min_p → temperature → dist) از llama.cpp با لود vocab-only (بدون وزن و بدون استنتاج CPU) استفاده می‌کنند.
> - **پشتیبانی مدل:** planner فقط معماری‌های `llama` و `mistral` با چیدمان تنسور کامل، GQA، RoPE کامل و بدون rope-scaling، بدون بایاس/MoE/QK-norm/rope_freqs و با شکل‌ها و انواع سازگار را می‌پذیرد؛ دلیل رد شدن هر مدل در `/api/gpu/plan` و خطای `engine=gpu` می‌آید.
> - **پایش و بنچمارک:** `/api/gpu` حالا وضعیت و telemetry مدل GPU را هم برمی‌گرداند (`model_busy`، `model_on_gpu`، `ops_backend`، `ops_reference`، `model_layers`، `model_ctx`، `weights_f16`، `last_tok_per_sec`، `model_pool_bytes`، `model_store_bytes`، `model_pool_used`، `model_kv_bytes`). کارت «GPU» صفحه‌ی وب این وضعیت‌ها را نشان می‌دهد، دکمه‌ی بنچمارک دارد و `/api/gpu/bench` زمان‌بندی prefill/decode را برمی‌گرداند.
> - **شبیه‌سازی روی کامپیوتر:** در بیلد میزبان با `USE_LLAMA=1` (بدون `PS4LLM_HAVE_GPU`) می‌توان با `PS4LLM_GPU_EMULATE=1` همین مسیر استنتاج GPU را با عملیات مرجع C بدون GCN واقعی اجرا کرد. بیلد میزبان پیش‌فرض (`USE_LLAMA=0`) موتور GPU را در دسترس گزارش نمی‌دهد و همه‌چیز روی CPU/دمو می‌ماند.
> - **رفتار خطا:** اگر runtime/خودآزما در دسترس نباشد، مدل پشتیبانی نشود یا لود GPU شکست بخورد، `auto` با پیام واضح به CPU برمی‌گردد و `gpu` خطا می‌دهد؛ اگر خطای GPU هنگام استنتاج رخ دهد، درخواست با پیام واضح شکست می‌خورد و برنامه کرش نمی‌کند. مسیر CPU همیشه با `engine=cpu` یا `auto` برای مدل‌های پشتیبانی‌نشده در دسترس است.
> - **تست نشده روی سخت‌افزار واقعی:** این محیط به کنسول PS4 دسترسی ندارد؛ اجرای واقعی GNM، صحت عددی کرنل‌های GCN و کارایی روی سخت‌افزار هنوز تأیید نشده‌اند. وضعیت در `/api/gpu`، `/health`، `/api/info` و کارت GPU صفحه‌ی وب دیده می‌شود.

---

## ۷) بیلد و تست روی کامپیوتر (اختیاری، برای برنامه‌نویس‌ها)

با WSL / لینوکس / مک / MSYS2:

```bash
make                          # نسخه‌ی سبک با بک‌اند آزمایشی → ./build/ps4llm
make USE_LLAMA=1              # بیلد واقعی با llama.cpp (اول: bash scripts/build_llama_host.sh)
./build/ps4llm                # http://localhost:1234
python scripts/smoke_test.py
```

برای تست مسیر GPU روی کامپیوتر (بدون کنسول)، بیلد میزبان را با llama.cpp بسازید (`USE_LLAMA=1`) و متغیر `PS4LLM_GPU_EMULATE=1` را قبل از اجرا بگذارید؛ در این حالت کرنل‌های GPU با پیاده‌سازی مرجع C شبیه‌سازی می‌شوند و `/api/gpu` با `reference:true` و `backend:host-reference` گزارش می‌دهد. بیلد میزبان پیش‌فرض (`USE_LLAMA=0`) موتور GPU را در دسترس ندارد و برای تست API/UI دمو کافی است.

همان کد `src/*.c` روی PS4 هم کامپایل می‌شود؛ فقط `Makefile.ps4` تولچین و فلگ‌های متفاوت دارد.

---

## ۸) ساختار پروژه

```
src/
  main.c          نقطه ورود: کانفیگ، انتخاب پوشه مدل، شروع سرور، چاپ آدرس
  httpd.c/.h      وب‌سرور کوچک HTTP/1.1 (هر اتصال یک ترد، استریم SSE)
  api.c/.h        مسیرها: /v1/* ، /api/* ، سرو کردن صفحه وب، آپلود GGUF
  engine.h        API عمومی موتور استنتاج (engine_load/chat/free و وضعیت GPU)
  backend.c       روتر موتور: انتخاب خودکار CPU/GPU بر اساس engine_mode
  engine.cpp      موتور CPU: llama.cpp (یا استاب دمو بدون llama.cpp)
  gpu_engine.c/.h موتور GPU: رابط انتخاب موتور + اتصال runtime/planner/inference (فاز ۳/۴)
  gpu_runtime.c/.h runtime GCN: حافظه‌ی مستقیم، بافر PM4، ارسال GNM و خودآزما
  gpu_plan.c/.h   تحلیل GGUF و تصمیم‌گیری درباره‌ی اجرای مدل روی GPU
  gpu_pool.c/.h   تخصیص‌دهنده‌ی استخر حافظه‌ی GPU (direct memory روی PS4)
  gpu_kernels.c/.h توصیف‌گر کرنل‌های GCN (کد، اندازه‌ی kernarg، LDS)
  gpu_kernels.cl  کرنل‌های OpenCL ترانسفورمر (matvec f32/f16/q4_0/q8_0، rmsnorm، rope، add)
  gpu_kernels_gen.h / gpu_kernels_ids.h (تولیدشده) کد ماشین GCN + شناسه‌ها
  gpu_ops.c/.h    dispatch روی GPU + پیاده‌سازی مرجع C برای شبیه‌سازی میزبان
  gpu_tensor.c/.h بارگذاری/تبدیل تنسورهای GGUF در استخر GPU
  gpu_infer.c/.h  استنتاج ترانسفورمر (embedding، لایه‌ها، KV cache، چت، sampling، بنچمارک)
  gpu_selftest.cl کرنل OpenCL خودآزما (منبع GCN2/gfx701)
  gpu_kernel_selftest.h (تولیدشده) کد ماشین GCN کرنل خودآزما + متادیتای dispatch
  gguf.c/.h       خواندن هدر/متادیتا/جدول تنسورهای GGUF + اسکن پوشه مدل‌ها
  json.c/.h       پارسر JSON بدون وابستگی
  util.c/.h       بافر رشته، فایل، IP محلی، ابزار شبکه
  web_assets.c    (تولیدشده) صفحه وب جاسازی‌شده در باینری
web/              index.html ، style.css ، app.js  (RTL فارسی، بدون CDN)
pkg/sce_sys/      icon0.png
cmake/            toolchain فایل PS4 برای CMake
scripts/          gen_assets.py ، make_icon.py ، gen_gpu_kernels.py ، build_llama_ps4.sh ،
                  build_ps4.sh ، build_llama_host.sh ، mock_server.py ، smoke_test.py
Makefile          بیلد میزبان (تست)
Makefile.ps4      بیلد PS4 و ساخت pkg (OpenOrbis)
.github/workflows/build-ps4.yml   ساخت خودکار PKG در گیت‌هاب
```

> نکته‌ی کرنل GPU: کد ماشین GCN هر دو مجموعه کرنل (خودآزما و ترانسفورمر) از پیش کامپایل شده و در `src/gpu_kernel_selftest.h` و `src/gpu_kernels_gen.h` نگهداری می‌شود تا بیلد PS4 به کامپایلر AMDGPU نیاز نداشته باشد. اگر `src/gpu_selftest.cl`، `src/gpu_kernels.cl` یا فلگ‌های کامپایل را عوض کردید، با `python scripts/gen_gpu_kernels.py` (نیازمند Zig 0.13؛ مسیر را با `ZIG=...` هم می‌توان داد) هر دو هدر را دوباره بسازید و کامیت کنید.

نکته‌ی نسخه‌ی llama.cpp: `engine.cpp` با API جدید llama.cpp نوشته شده (`llama_model_load_from_file`، `llama_init_from_model`، `llama_model_get_vocab`، `llama_sampler_*`). نسخه‌ی llama.cpp در `scripts/build_llama_ps4.sh` و `.github/workflows/build-ps4.yml` روی کامیت `add4be32f486fccc6fa992d6bb8ea4c70cb37340` قفل شده است (`LLAMA_COMMIT`). `Makefile.ps4` خودش تشخیص می‌دهد کدام تابع پاک‌سازی KV کش را دارد (`PS4LLM_KV_STYLE`).

---

## ۹) عیب‌یابی

| مشکل | راه‌حل |
|---|---|
| صفحه سیاه روی PS4 | طبیعی است؛ اپ رابط گرافیکی ندارد و فقط وب‌سرور اجرا می‌کند. اپ را باز نگه دارید و از گوشی/کامپیوتر `http://<IP-پی‌اس۴>:1234` را باز کنید |
| صفحه باز نمی‌شود | PS4 و گوشی روی یک Wi‑Fi باشند؛ IP و پورت چاپ‌شده را چک کنید؛ یک بار اپ را ببندید و باز کنید |
| `curl: (56) Recv failure: Connection was reset` یا قطع‌شدن فوری اتصال | نسخه‌ی قدیمی برنامه هنگام اولین درخواست به‌خاطر TLS خراب در تولچین OpenOrbis کرش می‌کرد. در کد جدید `__thread` از `http_header` حذف شده؛ پکیج را با آخرین سورس دوباره بسازید و نصب کنید |
| «هیچ فایل gguf پیدا نشد» | فایل را از صفحه وب آپلود کنید یا در `/data/models` بگذارید و دکمه ↻ را بزنید |
| خطای لود مدل | RAM کافی نیست (مدل بزرگ‌تر از ~۳ گیگ نریزید) یا فایل GGUF خراب/نسخه‌ی خیلی جدید است؛ `ctx` را کم کنید |
| جواب‌ها آزمایشی‌اند (`backend: demo-stub`) | بیلد با `USE_LLAMA=0` بوده؛ با llama.cpp بسازید |
| خیلی کند است | مدل کوچک‌تر (۰.۵B)، `threads=6`، `max_tokens` کمتر، `ctx` کمتر |
| خطای 404 مدل | نام دقیق مدل را از `/v1/models` بردارید |
| پورت اشغال است | در `ps4llm.conf` مقدار `port` را عوض کنید |
| در بیلد لینوکس: `Couldn't find a valid ICU package` یا `libssl.so.1.1: cannot open shared object file` | مربوط به `PkgTool.Core` است، نه کامپایلر. کتابخانه‌های `libssl1.1` و `libicu66` (از مخزن Ubuntu 20.04) را اکسترکت کنید و `LD_LIBRARY_PATH` را به پوشه‌ی `usr/lib/x86_64-linux-gnu` آن‌ها بدهید؛ ورک‌فلو همین کار را خودکار انجام می‌دهد |
| در بیلد: `no member named 'use_mmap'` یا `duplicate symbol: ggml_type_name` | نسخه‌ی llama.cpp با کد هماهنگ نبوده؛ کش قدیمی llama.cpp را پاک کنید (یا `LLAMA_COMMIT` را عوض نکنید) و دوباره بیلد بگیرید |
| با `engine=gpu` خطا می‌گیرم | متن خطا (و `/api/gpu/plan?model=...`) دلیل دقیق را می‌گوید: runtime در دسترس نیست، معماری/چیدمان پشتیبانی نمی‌شود (فقط llama/mistral سازگار)، کوانت/شکل نامعتبر است یا بودجه‌ی ۳۵۸۴ MiB کافی نیست. برای همان مدل `engine=auto` (fallback به CPU) یا `engine=cpu` بگذارید |
| `/api/gpu/bench` می‌گوید benchmark نیاز به GPU دارد یا «no model loaded» | اول یک درخواست چت بفرستید یا `/api/load` بزنید تا مدل لود شود؛ بنچمارک فقط روی مدل لودشده‌ی GPU اجرا می‌شود، نه مدل CPU یا وقتی مدلی لود نشده است |
| `/api/gpu/release` حافظه را آزاد نمی‌کند | تا وقتی مدل GPU لود شده، release استخر runtime را نمی‌بندد؛ اول با `/api/unload` مدل را آزاد کنید یا مدل دیگری لود کنید |
| در `/api/gpu` نوشته «GPU runtime is not compiled in this build» | بیلد میزبان (کامپیوتر) عمداً بدون GNM است؛ این پیام فقط در بیلد PS4 معنی ندارد. برای تست واقعی باید `PS4LLM.pkg` را روی کنسول اجرا کنید |
| خودآزمای GPU در PS4 شکست می‌خورد | خروجی `POST /api/gpu/selftest` و `last_error` را ببینید. اگر خطای تخصیص حافظه است، حافظه‌ی مستقیم آزاد کم است (اپ سنگین دیگری باز است)؛ اگر timeout یا mismatch است، احتمالاً فریمور/مدل GPU با GCN2 تفاوت دارد. برنامه در هر حالت روی CPU ادامه می‌دهد |
| روی PS4 هنگام نصب: `unable to install package (-2137456555)` (کد `0x80990055` = `SCE_BGFT_ERROR_INVALID_CONTENTID`) | `TITLE_ID`/`CONTENT_ID` در `Makefile.ps4` فرمت معتبر PS4 را ندارد. `TITLE_ID` باید دقیقاً ۴ حرف بزرگ + ۵ رقم باشد (مثل `BREW74201`) و `CONTENT_ID` به شکل `IV0000-<TITLE_ID>_00-<۱۶ کاراکتر A-Z/0-9>` باشد؛ رقم در بخش حرفی (مثل `PS4L00001`) باعث رد شدن پکیج می‌شود |

---

## محدودیت‌ها (صادقانه)

- در نسخه‌ی فعلی (فاز ۳ و ۴) استنتاج CPU با llama.cpp همچنان مسیر پایه و عمومی همه‌ی GGUFهاست. موتور GPU فقط معماری‌های `llama`/`mistral` سازگار (بدون بایاس، MoE، QK-norm، rope_scaling و partial RoPE) و مدل‌های داخل بودجه‌ی ۳۵۸۴ MiB را می‌پذیرد؛ attention/softmax، SiLU و sampling/توکن‌ساز هنوز روی CPU اجرا می‌شوند و وزن‌های ترانسفورمر در استخر GPU قرار می‌گیرند.
- موتور GPU و کرنل‌های GCN فقط روی بیلد PS4 معنی دارند؛ در این محیط بدون کنسول، صحت عددی/کارایی کرنل‌های واقعی GCN و ارسال GNM تست نشده است. مسیر استنتاج GPU با شبیه‌سازی مرجع C قابل تست است، و طراحی به‌گونه‌ای است که هر خطای GNM/حافظه/تایم‌اوت به پیام واضح و (در حالت `auto`) ادامه‌ی CPU منجر شود.
- GGUF دلخواه همیشه از مسیر CPU (llama.cpp) کار می‌کند؛ مدل‌های پشتیبانی‌نشده توسط موتور GPU به CPU برمی‌گردند.
- دستور PM4/GNM الهام‌گرفته از پروژه‌ی Garlic LLM (با لایسنس GPLv3) است؛ در نتیجه توزیع این پروژه باید با **GPLv3** سازگار باشد و شرایط آن (از جمله انتشار سورس) رعایت شود.
- ساخت PKG فقط با تولچین OpenOrbis ممکن است (سونی SDK لازم نیست).
- بیلد کامل llama.cpp برای PS4 سنگین است و در GitHub Actions رایگان ممکن است نیاز به کش/زمان بیشتری داشته باشد.
- خودتون باید حق قانونی استفاده از هر مدل GGUF را رعایت کنید.
