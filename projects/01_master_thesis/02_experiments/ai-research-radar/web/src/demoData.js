/**
 * Realistic sample items for Demo Mode preview before Firebase credentials are configured.
 */

export const DEMO_RADAR_ITEMS = [
  {
    itemId: "demo-1",
    title: "Evidential Concept Bottleneck Networks cho nhận diện hành vi từ video",
    summary_vi:
      "Đề xuất kết hợp nút cổ chai khái niệm thị giác–ngôn ngữ theo chuỗi thời gian với phân phối Dirichlet để lượng hóa độ bất định trên từng khung hình nhiễu.",
    why_it_matters:
      "Liên hệ trực tiếp với bài toán EngageNet khi cần vừa giải thích bằng khái niệm hành vi vừa xử lý nhãn ranh giới mờ.",
    category: "paper",
    tags: ["VLM", "Concept Bottleneck", "Evidential"],
    relevance_score: 10,
    source: "arXiv (Demo)",
    url: "https://arxiv.org/",
    metrics_text: "🔥 Demo Paper • CV/VLM",
    publishedAt: "2026-11-26T04:00:00Z",
    createdAt: "2026-11-26T04:00:00Z"
  },
  {
    itemId: "demo-2",
    title: "huggingface/smolagents — Framework Agentic AI gọn nhẹ hỗ trợ Tool Use",
    summary_vi:
      "Thư viện mã nguồn mở cho phép dựng multi-agent tự gọi hàm Python, tìm kiếm tài liệu và kiểm chứng đầu ra có cấu trúc với độ trễ thấp.",
    why_it_matters:
      "Có thể tham khảo pattern thiết kế tool calling cho đội Agent Research tự động.",
    category: "repo",
    tags: ["GitHub", "Agentic AI", "Python"],
    relevance_score: 9,
    source: "GitHub (Demo)",
    url: "https://github.com/huggingface/smolagents",
    metrics_text: "⭐ Demo Hot Repo • Python",
    publishedAt: "2026-11-26T03:00:00Z",
    createdAt: "2026-11-26T03:00:00Z"
  },
  {
    itemId: "demo-3",
    title: "Xu hướng trọng số tin cậy khung hình thay thế AvgPool trong Video-VLM",
    summary_vi:
      "Nhiều nhóm nghiên cứu mới chuyển từ lấy trung bình đều khung hình sang cơ chế gating theo độ tin cậy để chống sụt điểm khi mất mặt hoặc mờ chuyển động.",
    why_it_matters:
      "Khắc phục trực tiếp điểm yếu của EngageCLIP khi gặp video học trực tuyến nhiều nhiễu.",
    category: "news",
    tags: ["Video VLM", "Reliability", "Trend"],
    relevance_score: 9,
    source: "Hacker News (Demo)",
    url: "https://news.ycombinator.com/",
    metrics_text: "▲ Demo Trend",
    publishedAt: "2026-11-26T02:00:00Z",
    createdAt: "2026-11-26T02:00:00Z"
  }
];

export const DEMO_REPORTS = [
  {
    reportId: "demo-report-1",
    topic: "Vision-Language Concept Bottleneck Models & Evidential Uncertainty cho Video Engagement",
    focus: "Thay thế AvgPool, xử lý nhãn tuyến tính 4 bậc và chạy gọn trên GPU Kaggle",
    depth: "deep",
    executive_summary:
      "Đây là bản xem thử giao diện Hội đồng Research. Sau khi bạn hoàn tất 3 bước cấu hình Firebase & GitHub Secrets trong README, Hội đồng 4 chuyên gia sẽ tự động quét arXiv + OpenAlex + GitHub và cập nhật báo cáo thật về đây mỗi ngày.",
    professor_analysis:
      "Giáo sư đánh giá sự kết hợp giữa Temporal Concept Bottleneck và Evidential Dirichlet (Ordinal-aware) giải quyết đồng thời hai lỗ hổng lớn: giải thích được theo hành vi học tập và không quá tự tin trên các mẫu ranh giới mờ (QWK người chấm ~0.73–0.79).",
    engineer_analysis:
      "Kỹ sư trưởng khuyến nghị giữ CLIP ViT-B/16 đóng băng, trích đặc trưng trước 1 lần sang file nén rồi chỉ huấn luyện Concept Adapter nhẹ + Temporal Encoder + Evidential Head. Cấu hình này chạy gọn dưới 10 GB VRAM trên Kaggle T4/P100.",
    reviewer_critique:
      "Phản biện lưu ý cần tách tuyệt đối theo Subject ID (91 Train / 11 Val / 26 Test) trên EngageNet và bắt buộc báo cáo thêm Macro-F1, QWK, MAE, ECE bên cạnh Accuracy để chứng minh không bị lệch theo lớp đa số.",
    synthesis_actions: [
      "Hoàn tất cấu hình Firebase & GitHub Secrets để bật chế độ cập nhật realtime 24/7.",
      "Thử nghiệm bước M0 (MARLIN + CLIP AvgPool) làm mốc đối chiếu sạch trên Kaggle.",
      "Đọc kỹ bài EC-CEM (ICML 2026) và MoTIF (NeurIPS 2026) trong thư mục 02_Chua_Doc."
    ],
    cited_papers: [
      {
        title: "PriorNet: Prior-Guided Engagement Estimation from Face Video",
        venue_year: "arXiv 2026",
        url: "https://arxiv.org/abs/2605.03615",
        key_contribution: "Ước lượng bất định Dirichlet + zero-frame placeholder trên video khuôn mặt."
      },
      {
        title: "Concepts in Motion: Temporal Concept Bottleneck Model (MoTIF)",
        venue_year: "NeurIPS 2026",
        url: "https://arxiv.org/abs/2509.20899",
        key_contribution: "Mở rộng Concept Bottleneck từ ảnh tĩnh sang chuỗi thời gian video."
      }
    ],
    tags: ["Concept Bottleneck", "Evidential", "EngageNet", "Demo"],
    createdAt: "2026-11-26T01:00:00Z"
  }
];

export const DEMO_REQUESTS = [
  {
    id: "demo-req-1",
    topic: "So sánh Evidential Deep Learning vs Conformal Prediction cho nhãn thứ tự",
    focus: "Ưu tiên paper 2025-2026 và code PyTorch gọn nhẹ",
    depth: "deep",
    status: "completed",
    reportId: "demo-report-1",
    createdAt: "2026-11-26T00:30:00Z"
  }
];
