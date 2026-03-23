import cv2
import numpy as np

# [1] 가상 카메라 파라미터 설정 (Lens Calibration 결과값 시뮬레이션)
# 640 x 480 해상도의 절반인 320 , 240 입력
mtx = np.array([[800, 0, 320],
                [0, 800, 240],
                [0, 0, 1]], dtype=np.float32)
dist = np.array([-0.2, 0.1, 0, 0, 0], dtype=np.float32)

def get_relative_coordinates(image_path):
    """
    이미지를 불러와 왜곡을 보정하고, 기준점으로부터의 상대 좌표를 계산하는 함수
    """
    # [2] 이미지 로드 (파일이 없으면 가상의 이미지 생성)
    img = cv2.imread(image_path)
    if img is None:
        # 640x480 해상도의 '하얀색' 이미지 생성
        # np.ones()는 1로 가득 찬 배열을 만듭니다. 여기에 255를 곱해 하얀색을 만듭니다.
        img = np.ones((480, 640, 3), dtype=np.uint8) * 255
    
    h, w = img.shape[:2]

    # [3] 카메라 왜곡 보정 (Undistort)
    new_camera_mtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))
    undistorted_img = cv2.undistort(img, mtx, dist, None, new_camera_mtx)

    # [4] 가상의 Fiducial Mark 점 3개 좌표 정의 (동일)
    detected_points = np.array([[150, 400], [450, 410], [155, 100]], dtype=np.float32)

    # [5] 상대 좌표 계산 (동일)
    origin = detected_points[0]
    
    relative_coords = []
    for p in detected_points:
        rel_x = p[0] - origin[0]
        rel_y = p[1] - origin[1]
        relative_coords.append((rel_x, rel_y))

    return undistorted_img, detected_points, relative_coords

# --- 메인 실행부 ---
if __name__ == "__main__":
    # 1. 시스템 가동 및 좌표 계산
    canvas, raw_pts, rel_pts = get_relative_coordinates('test.jpg')

    # 2. 터미널 결과 출력 (동일)
    print("="*30)
    print("   PCB 분석 결과 보고서   ")
    print("="*30)
    for i in range(len(raw_pts)):
        print(f"마커 {i+1}:")
        print(f"  - 절대 픽셀 좌표: ({raw_pts[i][0]}, {raw_pts[i][1]})")
        print(f"  - 상대 픽셀 좌표: ({rel_pts[i][0]}, {rel_pts[i][1]})")
        print("-"*30)

    # 3. 시각화 (이미지 위에 점과 텍스트 그리기)
    for i, p in enumerate(raw_pts):
        px, py = int(p[0]), int(p[1])
        
        # 점 그리기: 동일 (빨간색/초록색)
        color = (0, 0, 255) if i == 0 else (0, 255, 0)
        cv2.circle(canvas, (px, py), 10, color, -1)
        
        # 좌표 텍스트 써주기
        text = f"Mark {i+1}: ({int(rel_pts[i][0])}, {int(rel_pts[i][1])})"
        
        # [수정 2] 텍스트 색상을 '검은색' (0, 0, 0)으로 변경
        # 하얀색 배경 위에서 잘 보이게 하기 위함입니다.
        cv2.putText(canvas, text, (px + 15, py + 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # 4. 결과 창 띄우기
    cv2.imshow("PCB Coordinate System Test (White BG)", canvas)
    
    print("\n[INFO] 화면의 창을 클릭한 후 '아무 키'나 누르면 종료됩니다.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()