#include <opencv2/opencv.hpp>
#include <iostream>
#include <cstdio>

using namespace cv;
using namespace std;

int main() {
    // 注意把 videoconvert 放在 format=BGR 之前，避免 libcamerasrc 协商失败
    std::string pipeline =
        "libcamerasrc ! video/x-raw,width=640,height=360 ! "
        "videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=true max-buffers=1";

    cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
    if (!cap.isOpened()) {
        std::cerr << "无法打开 CSI 摄像头" << std::endl;
        return -1;
    }

    cv::Mat frame;
    int64 prev = cv::getTickCount();
    double fps = 0.0;

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        // 识别处理
        cv::Mat hsv;
        cvtColor(frame, hsv, COLOR_BGR2HSV);

        // 定义蓝色
        Scalar lower_blue(100, 50, 50); 
        Scalar upper_blue(130, 255, 255);

        Mat mask;
        inRange(hsv, lower_blue, upper_blue, mask);

        Mat kernel = getStructuringElement(MORPH_RECT, Size(5, 5));

        // 闭运算：填补灯条内部因过曝或反光产生的小黑洞
        morphologyEx(mask, mask, MORPH_CLOSE, kernel);
        
        // 开运算：断开灯条与周围细小干扰的连接，消除毛刺
        morphologyEx(mask, mask, MORPH_OPEN, kernel);

        vector<vector<Point>> contours;
        findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

        Mat result = frame.clone();

        for (const auto& contour : contours) {
            // 1. 计算面积
            double area = contourArea(contour);
            //if (area < 12000 || area > 50000) continue; // 过滤太小和太大的干扰（阈值需根据实际分辨率调整）

            // 2. 获取最小外接矩形
            RotatedRect rect = minAreaRect(contour);
            float width = rect.size.width;
            float height = rect.size.height;
        
            // 确保长边是 length，短边是 width
            float length = max(width, height);
            float short_side = min(width, height);
            
            // 3. 计算长宽比
            float ratio = length / short_side;
            
            // 4. 核心筛选：长宽比必须大于 3 (灯条是细长的)
            if (ratio > 3) {
                Point2f boxPointsArr[4];
                rect.points(boxPointsArr);
                for (int i = 0; i < 4; i++) {
                    line(result, boxPointsArr[i], boxPointsArr[(i+1)%4], Scalar(0, 255, 0), 2);
                }
            }
        }

        // 计算瞬时 FPS 并做指数平滑
        int64 now = cv::getTickCount();
        double dt = double(now - prev) / cv::getTickFrequency();
        prev = now;
        if (dt > 0) {
            double cur = 1.0 / dt;
            fps = (fps == 0.0) ? cur : fps * 0.9 + cur * 0.1;
        }

        // 左上角绘制 FPS
        char text[64];
        std::snprintf(text, sizeof(text), " %.1f", fps);
        cv::putText(result, text,
                    cv::Point(10, 30),              // 左上角位置
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.8,                            // 字号
                    cv::Scalar(255, 0, 0),          // 绿色 (BGR)
                    2,                              // 线宽
                    cv::LINE_AA);

        cv::imshow("CSI Camera", result);
        int key = cv::waitKey(1);
        if ( key == 'q' || key == 27 ) break;
    }
    return 0;
}