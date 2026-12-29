"""Dashboard cảnh báo sớm rủi ro học tập (OULAD)
Chạy từ thư mục gốc repo: streamlit run app/app.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Cảnh báo sớm rủi ro học tập - OULAD', layout='wide')
HERE = Path(__file__).resolve().parent
DATA_PROCESSED = HERE.parent / 'data' / 'processed'

EMOJI = {'Đỏ': '🔴', 'Vàng': '🟡', 'Xanh': '🟢'}
LIGHT_ORDER = ['Đỏ', 'Vàng', 'Xanh']
ACTION = {
    'Đỏ': 'Giảng viên/cố vấn liên hệ trực tiếp trong tuần này.',
    'Vàng': 'Gửi tin nhắn/email nhắc nhở tự động và theo dõi thêm 1-2 tuần.',
    'Xanh': 'Chưa cần can thiệp, tiếp tục theo dõi định kỳ.',
}

FEATURE_VI = {
    'pre_course_clicks': 'Click trước khi khóa học bắt đầu',
    'total_clicks': 'Tổng số click',
    'active_days': 'Số ngày có hoạt động',
    'max_inactive_gap': 'Khoảng nghỉ dài nhất (ngày)',
    'days_since_last_active': 'Số ngày chưa hoạt động gần đây',
    'last_2w_clicks': 'Tổng click 2 tuần gần nhất',
    'weekly_click_std': 'Độ lệch chuẩn click theo tuần',
    'active_weeks': 'Số tuần có hoạt động',
    'clicks_per_active_day': 'Click TB mỗi ngày hoạt động',
    'clicks_pct_in_course': 'Phân vị click trong khóa',
    'clicks_quiz': 'Click vào quiz',
    'clicks_forumng': 'Click vào diễn đàn',
    'clicks_oucontent': 'Click vào nội dung học',
    'clicks_resource': 'Click vào tài liệu',
    'due_count': 'Số bài đã đến hạn',
    'submitted_count': 'Số bài đã nộp',
    'missed_count': 'Số bài đến hạn chưa nộp',
    'avg_score': 'Điểm TB các bài đã nộp',
    'avg_delay': 'Nộp trễ TB (ngày, âm = sớm)',
    'num_of_prev_attempts': 'Số lần học lại',
    'studied_credits': 'Số tín chỉ đang học',
    'date_registration': 'Ngày đăng ký (so với khai giảng)',
    'code_module': 'Module',
    'gender': 'Giới tính',
    'highest_education': 'Trình độ học vấn',
    'imd_band': 'Nhóm thiếu thốn khu vực (IMD)',
    'age_band': 'Nhóm tuổi',
    'disability': 'Khuyết tật',
}

# Giả thuyết can thiệp (KHÔNG phải kết luận nhân quả, chỉ dùng biến hành vi)
HYPOTHESIS = {
    'total_clicks': 'Tương tác thấp: thử nhắn tin nhắc nhở và gợi ý lộ trình học tuần tới.',
    'active_days': 'Ít ngày hoạt động: thử nhắc lịch học đều đặn.',
    'active_weeks': 'Ít tuần hoạt động: thử nhắc lịch học đều đặn.',
    'max_inactive_gap': 'Có khoảng nghỉ dài: thử gửi nhắc khi 2 tuần liên tiếp không hoạt động.',
    'days_since_last_active': 'Vắng mặt nhiều ngày gần đây: thử hỏi thăm nhanh để phát hiện sớm khó khăn.',
    'last_2w_clicks': 'Tương tác 2 tuần gần nhất giảm mạnh: thử nhắc trọng tâm bài học tuần này.',
    'clicks_pct_in_course': 'Mức độ tương tác thấp hơn mặt bằng khóa: thử gợi ý kế hoạch học tối thiểu theo tuần.',
    'clicks_resource': 'Ít xem tài liệu học tập: thử gửi trực tiếp đường dẫn tài liệu cốt lõi của tuần.',
    'clicks_per_active_day': 'Mỗi phiên học tương tác ngắn: thử gợi ý chia nhỏ mục tiêu cho từng buổi học.',
    'weekly_click_std': 'Nhịp độ học giữa các tuần thất thường: thử khuyến nghị cố định khung giờ học hàng tuần.',
    'missed_count': 'Có bài đến hạn chưa nộp: liên hệ hỏi khó khăn, cân nhắc hỗ trợ gia hạn.',
    'avg_score': 'Điểm bài đầu thấp: thử mời tham gia buổi phụ đạo/ôn tập.',
    'avg_delay': 'Hay nộp trễ: thử nhắc hạn nộp và chia nhỏ mục tiêu.',
    'clicks_forumng': 'Ít tham gia diễn đàn: thử khuyến khích đặt câu hỏi/học nhóm.',
    'clicks_quiz': 'Ít làm quiz: thử gợi ý quiz luyện tập.',
    'clicks_oucontent': 'Ít xem nội dung học: thử nhắc các học liệu chính của tuần.',
    'pre_course_clicks': 'Chưa chuẩn bị trước khóa: thử gửi hướng dẫn làm quen hệ thống.',
    'num_of_prev_attempts': 'Đã học lại: thử trao đổi về phương pháp học.',
    'studied_credits': 'Tải học tập cao: thử tư vấn sắp xếp thời gian.',
}


def vi(name):
    return FEATURE_VI.get(name, name)


def find_extra_csv(name):
    """Tìm file CSV phụ ở app/ trước, không có thì tìm ở ../data/processed/"""
    for folder in (HERE, DATA_PROCESSED):
        p = folder / f'{name}.csv'
        if p.exists():
            return p
    return None


@st.cache_data
def load_all():
    pred = pd.read_parquet(HERE / 'demo_predictions.parquet')
    pred['prob_risk'] = pred['prob_risk'].clip(0.01, 0.99)
    metrics = pd.read_csv(HERE / 'demo_metrics.csv')
    with open(HERE / 'demo_config.json', encoding='utf-8') as f:
        cfg = json.load(f)

    extra_names = [
        'results_by_week',
        'cluster_profile',
        'prefixspan_patterns',
        'ablation_ABCD',
        'lgbm_vs_rf_bootstrap',
        'metrics_by_module_w6',
        'fairness_audit_w6',
    ]
    extras = {}
    for name in extra_names:
        path = find_extra_csv(name)
        if path is not None:
            extras[name] = pd.read_csv(path)
    return pred, metrics, cfg, extras


try:
    pred, metrics, cfg, extras = load_all()
except FileNotFoundError as e:
    st.error(f'Thiếu file dữ liệu demo: {e}. Hãy chạy Ô 6 trong notebook để xuất vào thư mục app/.')
    st.stop()

# ---------------- Thanh bên ----------------
st.sidebar.header('Bộ lọc')
weeks = sorted(pred['week'].unique())
week = st.sidebar.select_slider(
    'Mốc tuần dự đoán (chỉ dùng dữ liệu trước tuần này)',
    options=weeks,
    value=6 if 6 in weeks else weeks[0],
)
modules = sorted(pred['code_module'].astype(str).unique())
sel_modules = st.sidebar.multiselect('Module', modules, default=modules)
sel_lights = st.sidebar.multiselect('Mức đèn', LIGHT_ORDER, default=LIGHT_ORDER)

# Cải tiến 2: Ô tìm kiếm mã SV trên toàn bộ tập sinh viên
search_id = st.sidebar.text_input('Tìm mã SV (bỏ qua giới hạn top 1.000)', placeholder='VD: 11391').strip()

# Cải tiến 1: Nút bật/tắt chế độ vận hành thật
show_actual = st.sidebar.toggle('Hiện nhãn thực tế (kiểm chứng demo)', value=True)
if show_actual:
    st.sidebar.caption('Đang bật chế độ kiểm chứng: hiển thị nhãn kết quả cuối kỳ để đối chiếu.')
else:
    st.sidebar.caption('Đang bật chế độ vận hành thật: ẩn toàn bộ nhãn kết quả cuối kỳ.')

st.sidebar.divider()
st.sidebar.caption(
    f"Dữ liệu demo: kỳ {cfg['test_presentation']} "
    f"(huấn luyện trên {', '.join(cfg['train_presentations'])})."
)

# Lọc dữ liệu theo tuần và module, tính thứ hạng rủi ro trên toàn bộ d_week
d_week = pred[(pred['week'] == week) & (pred['code_module'].astype(str).isin(sel_modules))].copy()
d_week['id_student'] = d_week['id_student'].astype(int)
rank_col = 'score_raw' if 'score_raw' in d_week.columns else 'prob_risk'
d_week['risk_rank_pct'] = d_week[rank_col].rank(ascending=False, pct=True) * 100

sort_cols = ['prob_risk', 'score_raw'] if 'score_raw' in d_week.columns else ['prob_risk']
view = d_week[d_week['light'].isin(sel_lights)].sort_values(sort_cols, ascending=False)

if search_id:
    view = view[view['id_student'].astype(str).str.contains(search_id, regex=False)]

# ---------------- Tiêu đề & KPI ----------------
st.title('Bảng cảnh báo sớm rủi ro học tập')
sub_text = (
    f'Dự đoán tại tuần {week}: chỉ dùng tương tác và bài nộp trước ngày {7 * week}; '
    'sinh viên đã hủy đăng ký trước mốc này đã được loại.'
)
if show_actual:
    sub_text += ' Nhãn "kết quả thực tế" chỉ hiển thị để kiểm chứng demo, hệ thống thật sẽ không có nhãn này.'
st.caption(sub_text)

n = len(d_week)
c = st.columns(5)
c[0].metric('Số sinh viên', f'{n:,}')
for i, lt in enumerate(LIGHT_ORDER):
    cnt = int((d_week['light'] == lt).sum())
    c[i + 1].metric(f'{EMOJI[lt]} {lt}', f'{cnt:,}', f'{cnt / max(n, 1):.0%} lớp')

flag = d_week[d_week['light'].isin(['Đỏ', 'Vàng'])]
if show_actual:
    rec = flag['y'].sum() / max(d_week['y'].sum(), 1)
    c[4].metric(
        'Bắt được SV trượt/bỏ học (Đỏ+Vàng)',
        f'{rec:.0%}',
        f'gắn cờ {len(flag) / max(n, 1):.0%} lớp',
        delta_color='off',
    )
else:
    c[4].metric(
        'Tỷ lệ gắn cờ (Đỏ+Vàng)',
        f'{len(flag) / max(n, 1):.0%}',
        f'{len(flag):,} SV cần theo dõi',
        delta_color='off',
    )

tab1, tab2, tab3, tab4 = st.tabs(
    ['Bảng cảnh báo', 'Chi tiết sinh viên', 'Hiệu năng mô hình', 'Khai phá hành vi']
)

# ---------------- Tab 1: Bảng cảnh báo ----------------
with tab1:
    show_data = {
        'Mã SV': view['id_student'].values,
        'Module': view['code_module'].astype(str).values,
        'Đèn': [f'{EMOJI[x]} {x}' for x in view['light']],
        'Xác suất rủi ro': view['prob_risk'].round(3).values,
        'Top rủi ro (%)': [
            '< 0.1%' if p < 0.1 else f'{p:.1f}%'
            for p in view['risk_rank_pct']
        ],
        'Tổng click': view['val__total_clicks'].round(0).values,
        'Số ngày hoạt động': view['val__active_days'].values,
        'Khoảng nghỉ dài nhất': view['val__max_inactive_gap'].values,
        'Bài chưa nộp': view['val__missed_count'].values,
    }
    if 'val__days_since_last_active' in view.columns:
        show_data['Vắng mặt gần đây (ngày)'] = view['val__days_since_last_active'].values
    if show_actual:
        show_data['Kết quả thực tế (demo)'] = view['y'].map({1: 'Trượt/Bỏ học', 0: 'Đạt'}).values

    show = pd.DataFrame(show_data)
    if search_id:
        st.write(f'Tìm thấy **{len(show):,}** sinh viên khớp mã "{search_id}".')
    else:
        st.write(f'Hiển thị {min(len(show), 1000):,} / {len(show):,} sinh viên, xếp theo rủi ro giảm dần.')

    st.dataframe(
        show.head(1000),
        hide_index=True,
        column_config={
            'Xác suất rủi ro': st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format='%.2f'),
        },
    )
    st.download_button(
        'Tải danh sách (CSV)',
        show.to_csv(index=False).encode('utf-8-sig'),
        file_name=f'canh_bao_tuan_{week}.csv',
        mime='text/csv',
    )

# ---------------- Tab 2: Chi tiết sinh viên ----------------
with tab2:
    if view.empty:
        st.info('Không có sinh viên nào khớp bộ lọc hoặc mã SV đang tìm.')
    else:
        cand = view if search_id else view.head(1000)
        def fmt_top(pct):
            return '< 0.1%' if pct < 0.1 else f'{pct:.1f}%'

        labels = [
            f"{r.id_student} | {r.code_module} | {EMOJI[r.light]} {r.light} ({r.prob_risk:.0%} — Top {fmt_top(r.risk_rank_pct)})"
            for r in cand.itertuples()
        ]
        choice = st.selectbox(
            'Chọn sinh viên (xếp theo rủi ro giảm dần)',
            range(len(cand)),
            format_func=lambda i: labels[i],
        )
        row = cand.iloc[choice]

        left, right = st.columns([1, 2])
        with left:
            st.subheader(f"{EMOJI[row['light']]} Mức {row['light']}")
            st.metric('Xác suất rủi ro (đã hiệu chỉnh)', f"{row['prob_risk']:.0%}")
            # Cải tiến 3: Thứ hạng rủi ro & 3 chỉ số hành vi cốt lõi
            st.caption(f"Thứ hạng: **Top {fmt_top(row['risk_rank_pct'])}** rủi ro cao nhất tuần {week} (trong các module đã chọn).")

            m1, m2, m3 = st.columns(3)
            m1.metric('Tổng click', f"{row['val__total_clicks']:.0f}")
            if 'val__days_since_last_active' in row.index:
                m2.metric('Vắng gần đây', f"{row['val__days_since_last_active']:.0f} ngày")
            else:
                m2.metric('Ngày hoạt động', f"{row['val__active_days']:.0f}")
            m3.metric('Bài chưa nộp', f"{row['val__missed_count']:.0f}")

            st.write('**Gợi ý hành động:** ' + ACTION[row['light']])
            if show_actual:
                st.caption('Kết quả thực tế (chỉ để kiểm chứng demo): ' + ('Trượt/Bỏ học' if row['y'] == 1 else 'Đạt'))

        shap_cols = [c_ for c_ in pred.columns if c_.startswith('shap__')]
        s = row[shap_cols].astype(float)
        s.index = [c_[len('shap__'):] for c_ in s.index]
        top = s.reindex(s.abs().sort_values(ascending=False).index).head(10).iloc[::-1]

        def fmt(f):
            v = row['val__' + f]
            if pd.isna(v) or str(v).strip().lower() == 'nan':
                return 'Chưa có điểm' if f == 'avg_score' else 'Thiếu dữ liệu'
            return f'{v:.1f}' if pd.api.types.is_number(v) and not isinstance(v, bool) else str(v)

        with right:
            fig, ax = plt.subplots(figsize=(7, 4.2))
            ax.barh(
                [f'{vi(f)} = {fmt(f)}' for f in top.index],
                top.values,
                color=['#d62728' if v > 0 else '#1f77b4' for v in top.values],
            )
            ax.axvline(0, color='black', linewidth=0.8)
            ax.set_xlabel('Đóng góp vào điểm rủi ro (log-odds). Đỏ: tăng rủi ro, xanh: giảm rủi ro')
            ax.set_title('10 đặc trưng đóng góp nhiều nhất vào dự đoán của sinh viên này')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.markdown('**Giả thuyết can thiệp (cần kiểm chứng, không phải kết luận nguyên nhân):**')
        pos = [f for f in s[s > 0].sort_values(ascending=False).index if f in HYPOTHESIS][:3]
        if pos:
            for f in pos:
                st.write(f'- {HYPOTHESIS[f]} *(đặc trưng: {vi(f)} = {fmt(f)})*')
        else:
            st.write('- Mô hình gắn cờ chủ yếu dựa trên đặc điểm nền, nên xem xét thủ công.')
        st.caption('Lưu ý: đóng góp của đặc trưng mô tả cách mô hình tính điểm, không chứng minh quan hệ nhân quả.')

# ---------------- Tab 3: Hiệu năng mô hình ----------------
with tab3:
    st.subheader('Chất lượng cảnh báo theo mức đèn (mốc tuần đang chọn)')
    g = d_week.groupby('light').agg(so_SV=('y', 'size'), ty_le_truot_thuc_te=('y', 'mean')).reindex(LIGHT_ORDER).fillna(0)
    g['ty_le_lop'] = g['so_SV'] / max(g['so_SV'].sum(), 1)
    g.index = [f'{EMOJI[i]} {i}' for i in g.index]
    st.dataframe(g.round(3))
    st.caption(
        f"Tỷ lệ trượt/bỏ học chung của lớp: {d_week['y'].mean():.1%}. Ngưỡng đèn suy từ validation: "
        f"Vàng = ngưỡng đạt Recall {cfg['target_recall']:.0%}, Đỏ = nhóm {cfg['red_capacity']:.0%} có rủi ro cao nhất."
    )

    st.subheader('PR-AUC theo mốc tuần')
    if 'results_by_week' in extras:
        piv = extras['results_by_week'].pivot(index='week', columns='model', values='PR_AUC')
        st.line_chart(piv)
        st.caption('Rule_Baseline là luật 0-1 nên PR-AUC chỉ phản ánh tỷ lệ nền; so sánh có ý nghĩa là giữa LR, RandomForest và LightGBM.')
    else:
        st.line_chart(metrics.set_index('week')[['PR_AUC']])

    st.subheader('Chỉ số mô hình triển khai (LightGBM + hiệu chỉnh Isotonic) trên kỳ test')
    st.dataframe(metrics.round(4), hide_index=True)

    if 'lgbm_vs_rf_bootstrap' in extras:
        st.subheader('Đối sánh Bootstrap 95% CI: LightGBM tinh chỉnh vs. Random Forest (tuần 6)')
        st.dataframe(extras['lgbm_vs_rf_bootstrap'], hide_index=True)

    # Cải tiến 4: Biểu đồ cho Module & Fairness Audit
    if 'metrics_by_module_w6' in extras:
        st.subheader('Hiệu năng mô hình theo từng Module (tuần 6, tập test 2014J)')
        df_mod = extras['metrics_by_module_w6']
        col_tbl, col_cht = st.columns([1.3, 1])
        with col_tbl:
            st.dataframe(df_mod, hide_index=True)
        with col_cht:
            plot_mod = df_mod[~df_mod['Module'].astype(str).str.contains('TOÀN BỘ', case=False)]
            st.bar_chart(plot_mod.set_index('Module')['PR_AUC'])
            st.caption('So sánh PR-AUC giữa các học phần.')

    if 'fairness_audit_w6' in extras:
        st.subheader('Kiểm tra công bằng giữa các nhóm sinh viên (Fairness Audit, tuần 6)')
        st.caption('Chỉ hiển thị các phân nhóm có từ 50 ca nguy cơ (y = 1) trở lên.')
        df_fair = extras['fairness_audit_w6']
        st.dataframe(df_fair, hide_index=True)
        if {'Phan_nhom', 'Recall_TPR (Bắt trúng)', 'FPR (Báo động giả)'}.issubset(df_fair.columns):
            fair_plot = df_fair[['Phan_nhom', 'Recall_TPR (Bắt trúng)', 'FPR (Báo động giả)']].copy()
            fair_plot = fair_plot.set_index('Phan_nhom')
            st.bar_chart(fair_plot)
            st.caption('So sánh tỷ lệ bắt trúng (Recall/TPR) và báo động giả (FPR) giữa các nhóm nhân khẩu học.')

# ---------------- Tab 4: Khai phá hành vi ----------------
with tab4:
    if not extras.keys() & {'cluster_profile', 'prefixspan_patterns', 'ablation_ABCD'}:
        st.info('Chưa có kết quả phân cụm/PrefixSpan. Hãy chạy Ô 8 trong notebook để xuất vào data/processed/.')
    if 'cluster_profile' in extras:
        st.subheader('Hồ sơ cụm hành vi (K-Means, tuần 6)')
        st.dataframe(extras['cluster_profile'], hide_index=True)
    if 'prefixspan_patterns' in extras:
        st.subheader('Chuỗi hành vi có lift cao với nhóm rủi ro (PrefixSpan, tuần 6)')
        st.caption('Z = 0 click, L = thấp, M = trung bình, H = cao (theo từng tuần).')
        st.dataframe(extras['prefixspan_patterns'], hide_index=True)
    if 'ablation_ABCD' in extras:
        # Cải tiến 4 & 5: Tiêu đề rõ A-E, chú thích Delta 95% CI và biểu đồ cột PR-AUC
        st.subheader('Thí nghiệm đối chứng A–E (LightGBM tinh chỉnh, Bootstrap 95% CI)')
        st.caption(
            'So sánh đóng góp của K-Means (B), PrefixSpan (C), kết hợp (D) và bỏ 5 biến nhân khẩu học (E) '
            'so với mô hình gốc (A). Khoảng tin cậy Delta_95%CI chứa 0 nghĩa là khác biệt không có ý nghĩa thống kê.'
        )
        df_abl = extras['ablation_ABCD']
        st.dataframe(df_abl, hide_index=True)
        if {'Thi_nghiem', 'PR_AUC'}.issubset(df_abl.columns):
            st.bar_chart(df_abl.set_index('Thi_nghiem')['PR_AUC'])
            st.caption('So sánh PR-AUC giữa 5 cấu hình đặc trưng A–E.')