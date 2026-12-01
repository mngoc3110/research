# AI Research Radar — Đội Agent Tin tức, Repo Hot & Hội đồng Nghiên cứu 24/7

Hệ thống gồm **2 đội Agent Python** chạy tự động 24/7 trên GitHub Actions, đẩy dữ liệu realtime vào **Cloud Firestore** để đọc mọi lúc trên **Mobile Web App PWA** (cài ra màn hình chính iPhone/Android như app thật, riêng tư chỉ mình tài khoản Google của bạn xem được).

---

## Kiến trúc dự án

- **Đội 1 (`agents/team_radar.py`):** `NewsScout` → `RepoHunter` → `ChiefEditor` — Quét Hacker News, Hugging Face Daily Papers/Hub, GitHub Hot Repos, arXiv mỗi **3 giờ**.
- **Đội 2 (`agents/team_research.py`):** Hội đồng 4 chuyên gia (**Giáo sư đầu ngành → Kỹ sư trưởng → Phản biện → Chủ tọa**) — Quét arXiv, OpenAlex, GitHub mỗi sáng **07:30 VN**, và xử lý yêu cầu đặt từ điện thoại mỗi **1 giờ**.
- **Mobile PWA (`web/`):** Giao diện mobile-first tối ưu đọc báo cáo dài, lắng nghe Firestore `onSnapshot` realtime, khóa riêng tư bằng Google Sign-In + `firestore.rules`.

---

## Hướng dẫn 3 bước kích hoạt chạy Cloud 24/7 (Miễn phí)

### Bước 1: Đăng nhập & tạo Firebase Project (chạy trên máy 1 lần)

1. Đăng nhập lại Firebase CLI (nếu phiên cũ hết hạn):
   ```bash
   npx -y firebase-tools@latest login --reauth
   ```
2. Tạo project mới (thay `<ten-project-duy-nhat>` bằng ID chữ thường + gạch ngang, ví dụ `ngoc-ai-radar-2026`):
   ```bash
   npx -y firebase-tools@latest projects:create <ten-project-duy-nhat> --display-name "AI Research Radar"
   npx -y firebase-tools@latest use <ten-project-duy-nhat>
   ```
3. Mở Firebase Console của project đó:
   - Vào **Firestore Database** → Tạo database (chọn **Standard edition** hoặc **Enterprise**, khu vực `asia-southeast1` gần Việt Nam).
   - Vào **Authentication → Sign-in method** → Bật nhà cung cấp **Google** (đảm bảo domain `<ten-project-duy-nhat>.web.app` và `localhost` nằm trong Authorized domains).
4. Lấy cấu hình Web SDK cho thư mục `web/`:
   ```bash
   npx -y firebase-tools@latest apps:create WEB "AI Research Radar Web" --project <ten-project-duy-nhat>
   npx -y firebase-tools@latest apps:sdkconfig WEB --project <ten-project-duy-nhat>
   ```
   Tạo file `web/.env` từ các giá trị vừa in ra:
   ```dotenv
   VITE_FIREBASE_API_KEY=...
   VITE_FIREBASE_AUTH_DOMAIN=<ten-project-duy-nhat>.firebaseapp.com
   VITE_FIREBASE_PROJECT_ID=<ten-project-duy-nhat>
   VITE_FIREBASE_STORAGE_BUCKET=...
   VITE_FIREBASE_MESSAGING_SENDER_ID=...
   VITE_FIREBASE_APP_ID=...
   VITE_OWNER_EMAIL=studenthcmhm@gmail.com
   ```
   *(Nếu bạn dùng Firestore Enterprise có Database ID riêng khác `(default)`, thêm `VITE_FIRESTORE_DATABASE_ID=<database-id>`.)*
5. Build & deploy toàn bộ Firestore Rules, Indexes và Mobile Web App lên Hosting:
   ```bash
   cd web && npm install && npm run build && cd ..
   npx -y firebase-tools@latest deploy --only firestore,hosting --project <ten-project-duy-nhat>
   ```
   Mở URL `https://<ten-project-duy-nhat>.web.app` trên điện thoại và chọn **Thêm vào màn hình chính**.

---

### Bước 2: Lấy Gemini API Key & Firebase Service Account

1. Lấy `GEMINI_API_KEY` miễn phí tại Google AI Studio: https://aistudio.google.com/app/api-keys
2. Trên Firebase Console → **Project Settings (⚙) → Service accounts** → bấm **Generate new private key** để tải file JSON về máy *(tuyệt đối không commit file này lên Git!)*.

---

### Bước 3: Đưa lên GitHub Actions để chạy tự động 24/7

1. Tạo một repository **Private** trên GitHub và push thư mục `ai-research-radar/` lên nhánh `main`.
2. Trên GitHub repo → **Settings → Secrets and variables → Actions → Repository secrets**, thêm 2 secret:
   - `GEMINI_API_KEY`: dán API key từ Google AI Studio.
   - `FIREBASE_SERVICE_ACCOUNT_JSON`: mở file JSON vừa tải ở Bước 2, copy toàn bộ nội dung dán vào.
   *(Tùy chọn trong **Variables**: nếu dùng Firestore Enterprise có Database ID riêng, thêm variable `FIRESTORE_DATABASE_ID`.)*
3. Vào tab **Actions** trên GitHub → chọn **Team 1 — Daily Tech & Repo Radar** → bấm **Run workflow** (và tương tự với **Team 2 — Daily Research Panel**). Điện thoại của bạn sẽ nhận ngay bài viết mới mà không cần tải lại trang!

---

## Chạy kiểm thử nhanh trên máy (không cần API key / không ghi Firestore)

```bash
python3 -m unittest discover -s tests
python3 -m agents.team_radar --fetch-only
python3 -m agents.team_research --mode daily --fetch-only
```
Nếu đã điền `.env` có `GEMINI_API_KEY`, thêm `--dry-run` (bỏ `--fetch-only`) để xem thử bản tin và báo cáo tiếng Việt đầy đủ trước khi đưa lên Cloud.
