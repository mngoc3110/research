# Quy tắc làm việc (do người dùng yêu cầu)

## Luôn kèm thanh tiến trình (progress bar)

Bất cứ tiến trình nào chạy lâu hoặc lặp qua nhiều phần tử đều phải có thanh tiến trình
để người dùng thấy đang chạy tới đâu và còn bao lâu:

- **Code tôi viết cho người dùng chạy** (xử lý dữ liệu, duyệt video/file, trích đặc trưng,
  huấn luyện, đánh giá, tải/giải nén...): luôn bọc vòng lặp bằng `tqdm`
  (dùng `from tqdm.auto import tqdm` để chạy tốt cả terminal lẫn Kaggle/Jupyter).
  Đặt `desc` mô tả bước đang làm, và với huấn luyện hiển thị thêm loss/metric qua `set_postfix`.
- **Lệnh shell chạy lâu**: ưu tiên công cụ có thanh tiến trình sẵn (`pip install` không dùng `-q`,
  `rsync --info=progress2`, `unzip`/`tar` qua `pv`, `kaggle ... ` giữ nguyên thanh tải...).
  Không tắt output tiến trình bằng `-q`/`>/dev/null` khi người dùng cần theo dõi.
- **Khi tôi tự chạy một tiến trình dài**: báo rõ đang ở bước nào/tổng bao nhiêu bước,
  và đọc lại log định kỳ để thông báo phần trăm hoàn thành thay vì chỉ nói "đang chạy".
- Nếu tổng số bước không biết trước, vẫn dùng thanh dạng đếm (`total=None`) và nêu rõ.
- Nếu một tác vụ thực sự không thể có progress bar, nói rõ lý do thay vì bỏ qua im lặng.
