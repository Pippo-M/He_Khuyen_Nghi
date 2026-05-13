import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# 1. Đọc CSV
df = pd.read_csv('')

# 2. Tạo ma trận User-Item
user_item_matrix = df.pivot_table(index='user_id', columns='program_name', values='rating')

# 3. Xử lý giá trị thiếu (NaN) bằng 0 (chưa đánh giá)
user_item_matrix_filled = user_item_matrix.fillna(0)

# 4. Tính độ tương đồng giữa người dùng bằng Cosine
user_similarity = cosine_similarity(user_item_matrix_filled)
user_similarity_df = pd.DataFrame(user_similarity, index=user_item_matrix.index, columns=user_item_matrix.index)

def get_recommendations(target_user_id, num_recommendations=2):
    # Lấy danh sách độ tương đồng của người dùng mục tiêu với users khác
    similar_users = user_similarity_df[target_user_id].sort_values(ascending=False)
    # Loại bỏ chính người dùng đó khỏi dsách tương đồng
    similar_users = similar_users.drop(target_user_id)
    # Tìm các chương trình mà người dùng mục tiêu chưa tham gia (giá trị NaN)
    target_user_ratings = user_item_matrix.loc[target_user_id]
    unrated_programs = target_user_ratings[target_user_ratings.isna()].index
    recommendations = {}
    # Duyệt các chương trình chưa đánh giá để tính điểm dự đoán
    for program in unrated_programs:
        score = 0
        similarity_sum = 0
        # Duyệt các users tương đồng nhất
        for other_user, similarity in similar_users.items():
            other_user_rating = user_item_matrix.loc[other_user, program]
            # Nếu người dùng tương đồng đã đánh giá chương trình này
            if not np.isnan(other_user_rating):
                score += similarity * other_user_rating
                similarity_sum += similarity
        if similarity_sum > 0:
            recommendations[program] = score / similarity_sum
    # Sắp & trả về các chương trình có điểm dự đoán cao nhất
    sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
    return sorted_recommendations[:num_recommendations]

# --- CHẠY THỬ NGHIỆM ---
target_user = 3
print(f"--- Gợi ý chương trình y tế cho người dùng ID: {target_user} ---")
recs = get_recommendations(target_user)

if not recs:
    print("Không có gợi ý phù hợp.")
else:
    for program, score in recs:
        print(f"Chương trình: {program} (Điểm dự đoán: {score:.2f}/5)")