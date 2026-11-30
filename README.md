# PulseRadar AI — Radar Heartbeat & Respiration Detection System

پروژه جامع و آماده اجرای **تشخیص راداری ضربان قلب و تنفس با هوش مصنوعی** (ترکیب **RF/DSP + OpenCV Time-Frequency Vision + PyTorch VitalNet-Fusion**)، طراحی‌شده برای همکاری مستقیم بین **مهندس هوش مصنوعی** و **مهندس برق (سیگنال و امواج)**.

---

## معماری سیستم (System Architecture)

1. **لایه پردازش سیگنال راداری (`backend/app/signal/`)**:
   - حذف DC Offset و بازتاب‌های ایستا (Static Clutter) با **Taubin Algebraic Circle Fitting** روی صفحه مختلط $I/Q$
   - استخراج فاز پیوسته بدون پرش با الگوریتم **DACM (Differentiate and Cross-Multiply)** و تبدیل به جابه‌جایی میکرومتری قفسه سینه (mm)
   - فیلتر تفکیک صفر-فاز Butterworth برای باند تنفس (`0.08–0.60 Hz`) و باند قلب (`0.75–3.00 Hz`)
   - شبیه‌ساز دقیق فیزیک رادار (`simulator.py`) برای سناریوهای Normal، Bradycardia، Tachycardia، Apnea، Motion Artifact و Low SNR

2. **لایه بینایی ماشین OpenCV (`backend/app/ai/opencv_vision.py`)**:
   - تبدیل پنجره‌های زمانی به طیف‌نگار STFT چندباندی
   - بهسازی تصویر طیف‌نگار با `cv2.bilateralFilter`، تقویت کنتراست `cv2.createCLAHE`، و بستن مرفولوژیک `cv2.morphologyEx` برای برجسته‌سازی خطوط فرکانسی ضربان قلب
   - رندر تصویر طیف‌نگار با `COLORMAP_TURBO` و نمایش خطوط راهنمای باند قلب و تنفس در پنل

3. **مدل یادگیری عمیق `VitalNet-Fusion` (`backend/app/ai/model.py`)**:
   - **شاخه A (1D ResNet + BiGRU + Temporal Attention)**: تحلیل ۴ کانال سری زمانی استخراج‌شده از رادار
   - **شاخه B (2D OpenCV Spectrogram CNN)**: استخراج الگوهای زمان-فرکانس از تصویر بهسازی‌شده با OpenCV
   - **خروجی چندوظیفه‌ای (Multi-Task)**: ضربان قلب (BPM)، نرخ تنفس (BrPM)، شاخص کیفیت سیگنال (SQI%) و تشخیص وضعیت (Normal / Apnea / Elevated / Motion Artifact)

4. **بک‌اند FastAPI + WebSocket (`backend/app/main.py`)** و **داشبورد مدرن React + TypeScript + Tailwind (`frontend/`)**:
   - پایش زنده استریم با نمودارهای Oscilloscope، صفحه مختلط I/Q، طیف‌نگار OpenCV و طیف FFT
   - آپلود فایل‌های واقعی مهندس برق (`.csv`, `.npz`, `.npy`, `.json`) با اعتبارسنجی خودکار قرارداد داده
   - پنل دو زبانه (فارسی / انگلیسی) با نمایش متریک‌های واقعی آموزش مدل و قرارداد نیازمندی‌های مهندس برق

---

## راهنمای سریع اجرا (Quick Start)

### ۱. اجرای بک‌اند (FastAPI + PyTorch + OpenCV)
```powershell
cd e:\HeartBeat&Respiration\backend
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

### ۲. اجرای فرانت‌اند (React + Vite)
```powershell
cd e:\HeartBeat&Respiration\frontend
npm run dev
```
سپس مرورگر را روی `http://localhost:5173` باز کنید.

---

## همکاری با مهندس برق (EE Handoff)

- مستند کامل نیازمندی‌های RF و فرمت دیتا: [`docs/EE_PREREQUISITES_AND_PROTOCOL.md`](docs/EE_PREREQUISITES_AND_PROTOCOL.md)
- اسکریپت اعتبارسنجی فایل‌های ارسالی مهندس برق:
  ```powershell
  backend\.venv\Scripts\python.exe scripts/validate_ee_data.py sample_data/sample_normal_60ghz.csv
  ```
- آموزش مجدد / Fine-tune مدل روی دیتای واقعی مهندس برق:
  ```powershell
  backend\.venv\Scripts\python.exe scripts/train_model.py --real-npz path/to/ee_dataset.npz --epochs 20
  ```

