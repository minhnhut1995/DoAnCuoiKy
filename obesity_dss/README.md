# Hệ hỗ trợ quyết định chế độ ăn uống dựa trên mức độ béo phì và chế độ sinh hoạt

Đồ án kết thúc học phần Hệ hỗ trợ quyết định – Nhóm 9 (NT25CTH)

| Thành viên | MSSV |
|---|---|
| Bùi Lê Minh Nhựt | 25TH0015 |
| Phạm Thị Minh Thuyết | 25TH0035 |
| Phan Minh Lãm | 25TH0029 |

Giảng viên hướng dẫn: TS. Phạm Thị Thu Thúy, Khoa Công nghệ thông tin, Trường Đại học Nha Trang.

## 1. Giới thiệu

Hệ thống hỗ trợ người trưởng thành khỏe mạnh lựa chọn chế độ ăn phù hợp với mục tiêu cân nặng. Hệ thống không chỉ dự đoán mức độ béo phì, mà còn đề xuất thực đơn, so sánh các phương án, phân tích ràng buộc khi không có phương án khả thi, và theo dõi lịch trình dinh dưỡng theo ngày.

Ứng dụng được xây dựng bằng Python và Streamlit, gồm năm chức năng:

1. Đánh giá tình trạng cân nặng bằng mô hình học máy kết hợp BMI.
2. Xác định nhu cầu năng lượng và chỉ tiêu dinh dưỡng theo mục tiêu duy trì, giảm hoặc tăng cân.
3. Đề xuất và tối ưu thực đơn một ngày bằng quy hoạch nguyên, có so sánh phương án và phê duyệt.
4. Lịch trình dinh dưỡng theo ngày: theo dõi calories và đa lượng, gợi ý phần còn lại trong ngày.
5. Danh mục thực phẩm với giá trị dinh dưỡng trên 100 g.

## 2. Người dùng và phạm vi

Đối tượng là người trưởng thành từ 18 đến 65 tuổi.

Kết quả của hệ thống chỉ mang tính tham khảo để hỗ trợ lựa chọn chế độ ăn, không thay thế chẩn đoán của bác sĩ hoặc tư vấn của chuyên gia dinh dưỡng.

## 3. Dữ liệu

**Dữ liệu mức độ béo phì.** Bộ dữ liệu UCI "Estimation of obesity levels based on eating habits and physical condition" gồm 2.111 bản ghi, 16 biến đầu vào và nhãn 7 mức (từ thiếu cân đến béo phì loại III). Khoảng 77% bản ghi là dữ liệu tổng hợp. Nguồn: Palechor, F. M., & de la Hoz Manotas, A. (2019), Data in Brief, 25, 104344, https://archive.ics.uci.edu/dataset/544. Dữ liệu không đi kèm repo do giấy phép và kích thước; người chạy cần tải về và đặt tại `data/obesity.csv`. File `data/sample_obesity.csv` là 50 dòng mẫu để kiểm tra định dạng.

**Dữ liệu thực phẩm.** `data/food_materials.csv` lưu thông tin dinh dưỡng trên 100 g cùng các nhãn `food_type` và `meal_role`. `ml/prepare_food_catalog.py` chuẩn hóa nguồn thực phẩm và gắn nhãn dựa trên nhóm thực phẩm và nguyên liệu được dùng trong `ChiTietCongThuc.csv`; mặc định cập nhật database hiện có, hoặc nhận CSV nguồn qua `--input`.

## 4. Kiến trúc và kỹ thuật DSS

**Mô hình học máy.** `ml/train_model.py` so sánh Logistic Regression và Random Forest, có thể bật thêm XGBoost bằng tham số `--xgboost`. Mỗi thuật toán được chạy trên hai cấu hình: có và không có chiều cao, cân nặng. Kết quả gồm Accuracy, Precision, Recall, Macro-F1, Macro-F1 trung bình qua 5-fold cross-validation, và ma trận nhầm lẫn. Phân loại chỉ dựa trên BMI (ngưỡng WHO) được dùng làm mốc đối chiếu. Giải thích được thực hiện bằng Permutation Importance trên tập kiểm tra.

**Công thức dinh dưỡng.** `dss/nutrition.py` tính năng lượng nghỉ cơ bản theo Mifflin–St Jeor (1990), nhân với hệ số vận động để ra TDEE, rồi điều chỉnh theo mục tiêu: duy trì bằng TDEE, giảm cân trừ 500 kcal, tăng cân cộng 300 kcal. Mức sàn an toàn là 1.500 kcal cho nam và 1.200 kcal cho nữ.

Chỉ tiêu đa lượng được tính theo phần trăm năng lượng: protein 15–30%, chất béo 20–35%, carbohydrate 45–60%. Các khoảng này nằm trong khoảng AMDR của IOM (2005) nhưng thu hẹp hơn để thực đơn thực tế hơn. Chất xơ tối thiểu là 30 g với nam và 25 g với nữ, cholesterol tối đa 300 mg. Các giả định này được ghi trong `dss/config.py` để nhóm điều chỉnh.

**Tối ưu thực đơn.** `dss/optimizer.py` giải bài toán quy hoạch nguyên (ILP) bằng PuLP và bộ giải CBC. `food_materials.csv` được gắn nhãn nguyên liệu chế biến dựa trên việc nguyên liệu xuất hiện trong `ChiTietCongThuc.csv` hoặc thuộc nhóm thịt, thủy sản, ngũ cốc, khoai củ, trứng, gia vị; các nguyên liệu này không được đưa vào thực đơn như món riêng. Thực phẩm thuộc các nhóm khác được đánh dấu ăn trực tiếp. Món có công thức được phân loại thành món chính, món phụ hoặc giải khát. Biến quyết định gồm khối lượng từng món theo bước 5 g và biến nhị phân chọn món. Ràng buộc gồm năng lượng trong khoảng ±5% mục tiêu, đa lượng và chất xơ trong khoảng đã nêu, số món và số nhóm tối thiểu để đảm bảo đa dạng, chính xác một món chính cho mỗi bữa chính người dùng chọn (mặc định 3 bữa/ngày), giới hạn khối lượng từng món và từng nhóm, và loại trừ theo nhóm hoặc theo món do người dùng chọn. Người dùng chọn ưu tiên cân bằng các đa lượng hoặc bám sát mục tiêu năng lượng. Mỗi lần giải sau đó loại phương án đã tìm để sinh ra các phương án khác nhau.

Khi không có phương án khả thi, hệ thống bỏ lần lượt từng nhóm ràng buộc để xác định nhóm gây xung đột, và báo cáo cho người dùng.

**Lịch trình.** Mục 4 giữ thực đơn theo từng ngày, tính tổng calories và đa lượng so với mục tiêu, và có thể gợi ý món cho phần còn lại trong ngày bằng cùng bộ tối ưu.

**Phê duyệt.** Người dùng chọn và phê duyệt một phương án ở mục 3. Hệ thống lưu lại phương án cùng mục tiêu và tiêu chí đã áp dụng, và cảnh báo khi mục tiêu thay đổi so với lúc duyệt.

## 5. Cài đặt và chạy

Yêu cầu Python 3.12 trở lên.

```bash
cd obesity_dss
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Phân loại/cập nhật database thực phẩm hiện có:

```bash
python ml/prepare_food_catalog.py
```

Khi có CSV nguồn gốc, tạo lại danh mục trước khi lưu vào `data/food_materials.csv`:

```bash
python ml/prepare_food_catalog.py --input /đường/dẫn/food_dataset.csv
```

Huấn luyện mô hình sau khi đặt `data/obesity.csv`:

```bash
python -m ml.train_model --data data/obesity.csv
```

Chạy kiểm thử logic tối ưu:

```bash
python -m tests.test_scenarios
```

Chạy ứng dụng:

```bash
python -m streamlit run app.py
```

Nếu chưa huấn luyện mô hình, ứng dụng vẫn chạy: chức năng 1 chỉ hiển thị đánh giá theo BMI, các chức năng còn lại hoạt động đầy đủ.

## 6. Hướng dẫn sử dụng nhanh

Ở mục 1, kết quả dự đoán và BMI hiển thị cùng mục tiêu dinh dưỡng. Ở mục 2, đặt ràng buộc, chọn số bữa chính (1–4), chọn ưu tiên và bấm Tối ưu thực đơn để xem các phương án 3–4 món; mỗi phương án luôn có đúng một món chính cho mỗi bữa đã chọn, còn các món khác có thể là món phụ hoặc giải khát. Tab Danh mục món ăn gồm Món Ăn để thêm món có sẵn từ dropdown vào `Favorite.csv`, xem công thức, chỉnh sửa tên/khối lượng phần ăn hoặc xóa món khỏi Favorite và công thức liên kết; bảng và công thức được đọc trực tiếp từ CSV. Tab Công thức mới dùng để tạo món riêng, lưu vào `Favorite.csv` và công thức vào `ChiTietCongThuc.csv`. `Favorite.csv` có cùng cấu trúc cột với `MonAn.csv`, nhưng mã món dùng định dạng `FAV-000001` để phân biệt. Tên món tạo mới không được trùng với món trong `MonAn.csv`. Dữ liệu được lưu dùng chung trong danh mục ứng dụng; thư mục dữ liệu cần có quyền ghi. Bật tùy chọn sử dụng món yêu thích để tối ưu từ các món trong danh sách yêu thích. Nếu danh mục món ăn không đạt mục tiêu chất xơ trong giới hạn 3–4 món, ứng dụng sẽ cảnh báo và hiển thị phương án dự phòng cùng lượng chất xơ thực tế. Chọn ngày và bấm “Thêm thực đơn vào lịch trình” để lưu phương án trực tiếp. Ở mục 3, chọn ngày cụ thể để xem lịch trình và chi tiết dinh dưỡng.

Ở mục 1, nhập cân nặng mục tiêu, ngày bắt đầu và thời gian lộ trình (tối thiểu 1 tuần); hệ thống tự hiển thị mục tiêu giảm cân, duy trì hoặc tăng cân. Nếu số tuần ngắn hơn mức tối thiểu ước tính theo giới hạn năng lượng của ứng dụng, hệ thống cảnh báo và tự nâng thời lượng lên mức đó. Calories và các ngưỡng đa lượng được tính lại theo lượng thay đổi cân nặng chia cho thời gian lộ trình. Bấm “Xác nhận mục tiêu” để lưu cân nặng và mục tiêu. Hồ sơ, mục tiêu và các chỉ số dinh dưỡng được lưu trong `data/personal.csv`; expander “Lưu trữ thông tin cá nhân” ở thanh bên cho phép xuất file CSV này hoặc tải CSV hợp lệ để đồng bộ lại. Biểu đồ xác suất hiển thị đủ 7 nhãn theo thứ tự classifier: thiếu cân, bình thường, thừa cân mức I/II và béo phì loại I/II/III.

Ở mục 3, chọn tuần trong lộ trình rồi chọn ngày trên hàng Thứ Hai–Chủ Nhật. Ngày hiện tại hoặc đã qua hiển thị nhật ký món đã ăn; ngày tương lai hiển thị kế hoạch ăn uống. Có thể thêm món từ `MonAn.csv` và `Favorite.csv`; khối lượng mặc định lấy theo khẩu phần trong cơ sở dữ liệu nhưng có thể điều chỉnh. Biểu đồ cuối trang theo dõi calories, protein, chất béo, carbohydrate, chất xơ và cholesterol trong toàn bộ lộ trình; bật/tắt checkbox để chọn các chỉ số cần xem.

## 7. Dữ liệu hồ sơ cá nhân

Sau khi gửi khảo sát, ứng dụng lưu hồ sơ vào `data/personal.csv`; khi xác nhận mục tiêu dinh dưỡng, ứng dụng cập nhật cân nặng mục tiêu, mục tiêu, ngày bắt đầu, thời lượng và các chỉ tiêu dinh dưỡng đã tính. Khi mở lại khảo sát, biểu mẫu điền sẵn dữ liệu đã lưu; có thể tải `personal.csv` ngay tại giao diện khởi đầu hoặc trong khu vực lưu trữ ở thanh bên. Các trang thực đơn và lịch trình tự dùng hồ sơ/mục tiêu đã nạp từ file này. Đây là một hồ sơ dùng chung trên máy chạy ứng dụng; người truy cập cùng ứng dụng có thể dùng hoặc thay thế dữ liệu đó. File được loại khỏi Git vì chứa thông tin sức khỏe cá nhân. Sao lưu hoặc xóa file để quản lý dữ liệu đã lưu.

## 8. Responsible DSS

Hệ thống nêu rõ phạm vi đối tượng, không thay thế bác sĩ hay chuyên gia dinh dưỡng, và hiển thị cảnh báo ở mọi kết quả đánh giá. Mô hình học máy được huấn luyện trên dữ liệu chủ yếu là dữ liệu tổng hợp, nên không dùng để chẩn đoán cá nhân. Hồ sơ và mục tiêu dùng chung được lưu trong `data/personal.csv`; lịch trình và phê duyệt chỉ tồn tại trong phiên làm việc. Món ăn do người dùng tạo được ghi vào các file CSV danh mục và dùng chung trong ứng dụng. Ngân sách không còn là ràng buộc trên giao diện vì giá thay đổi theo thị trường, và bản thân dữ liệu giá hiện chỉ là ước tính.

## 9. Giới hạn

Thực đơn tối ưu theo một ngày, chưa chia theo sáng, trưa, tối và bữa phụ, và chưa có thực đơn theo tuần. Mục tiêu năng lượng dùng công thức ước tính, không đo trực tiếp chuyển hóa cơ bản. Dữ liệu thực phẩm còn ít món và chủ yếu là món phổ biến, chưa bao phủ đầy đủ. Lịch trình không được lưu lâu dài. Mô hình học máy có độ chính xác phụ thuộc chất lượng dữ liệu tổng hợp.

## 10. Tài liệu tham khảo

Mifflin, M. D., et al. (1990). A new predictive equation for resting energy expenditure in healthy individuals. American Journal of Clinical Nutrition, 51(2), 241–247.

Giới hạn thâm hụt 500 kcal/ngày và dư 300 kcal/ngày là cấu hình của ứng dụng, không phải kê đơn y tế cá nhân. NHS khuyến nghị giảm cân từ từ khoảng 0,5–1 kg/tuần; MedlinePlus mô tả tăng cân từ từ bằng cách bổ sung khoảng 300–500 kcal/ngày. Hệ thống dùng 7.700 kcal/kg như quy đổi tĩnh xấp xỉ để phân bổ mục tiêu cân nặng theo số tuần; cân nặng thực tế không thay đổi tuyến tính, nên kết quả chỉ để tham khảo.

National Health Service. Lose weight. https://www.nhs.uk/better-health/lose-weight/

MedlinePlus. Weight gain diet. https://medlineplus.gov/ency/patientinstructions/000104.htm

Wishnofsky, M. (1958). Caloric equivalents of gained or lost weight. The American Journal of Clinical Nutrition, 6(5), 542–546. https://doi.org/10.1093/ajcn/6.5.542

National Institute of Diabetes and Digestive and Kidney Diseases. Body Weight Planner. https://www.niddk.nih.gov/health-information/weight-management/body-weight-planner

Institute of Medicine (2005). Dietary Reference Intakes for Energy, Carbohydrate, Fiber, Fat, Fatty Acids, Cholesterol, Protein, and Amino Acids. Washington, DC: The National Academies Press.

World Health Organization. Obesity and overweight. https://www.who.int/news-room/fact-sheets/detail/obesity-and-overweight

Palechor, F. M., & de la Hoz Manotas, A. (2019). Dataset for estimation of obesity levels based on eating habits and physical condition in individuals from Colombia, Peru and Mexico. Data in Brief, 25, 104344.

U.S. Department of Agriculture. FoodData Central. https://fdc.nal.usda.gov/