#include <opencv2/opencv.hpp>
#include <iostream>
#include <cstdio>

using namespace cv;
using namespace std;

enum class TargetColor { Red, Blue };
TargetColor target = TargetColor::Red;

int main() {
    // 注意把 videoconvert 放在 format=BGR 之前，避免 libcamerasrc 协商失败

    // std::string pipeline =
    //     "libcamerasrc ! video/x-raw,width=640,height=360 ! "
    //     "videoconvert ! video/x-raw,format=BGR ! "
    //     "appsink drop=true max-buffers=1";
    std::string pipeline =          // 短曝光
        "libcamerasrc ae-exposure-mode=short ! "
        "video/x-raw,width=640,height=360 ! "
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

        Mat mask;
        // 识别处理：R - max(G,B) 判断红色
        std::vector<cv::Mat> bgr;
        cv::split(frame, bgr);          // bgr[0]=B, bgr[1]=G, bgr[2]=R 

        if (target == TargetColor::Red){
            cv::Mat maxGB, redDiff;
            cv::max(bgr[1], bgr[0], maxGB);              // max(G, B)
            cv::subtract(bgr[2], maxGB, redDiff);        // R - max(G, B)
            cv::threshold(redDiff, mask, 45, 255, cv::THRESH_BINARY);       // 如果红色漏检，就降到 25–35；如果背景误检太多，就升到 60–80

            // 可选：排除太暗的噪点（先注释掉观察效果）
            cv::Mat bright;
            cv::threshold(bgr[2], bright, 100, 255, cv::THRESH_BINARY);
            cv::bitwise_and(mask, bright, mask);
        }
        else{
            // 识别处理
            cv::Mat hsv;
            cvtColor(frame, hsv, COLOR_BGR2HSV);

            // 定义蓝色
            Scalar lower_blue(100, 50, 50); 
            Scalar upper_blue(130, 255, 255);

            inRange(hsv, lower_blue, upper_blue, mask);

            cv::Mat bright;
            cv::threshold(bgr[0], bright, 100, 255, cv::THRESH_BINARY);
            cv::bitwise_and(mask, bright, mask);
        }

        Mat kernel = getStructuringElement(MORPH_RECT, Size(5 , 5)); // 核大小根据图像分辨率调整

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
            if (/*ratio > 3*/true) {
                Point2f boxPointsArr[4];
                rect.points(boxPointsArr);
                for (int i = 0; i < 4; i++) {
                    line(result, boxPointsArr[i], boxPointsArr[(i+1)%4], Scalar(0, 255, 0), 2);
                }
                // 打印信息调试
                cout << "找到灯条! 面积: " << area << ", 长宽比: " << ratio << endl;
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
        
        cv::putText(result,
                    target == TargetColor::Red ? "RED" : "BLUE",
                    cv::Point(10, 65),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8,
                    target == TargetColor::Red ? cv::Scalar(0, 0, 255)
                                            : cv::Scalar(255, 0, 0),
                    2, cv::LINE_AA);

        cv::imshow("CSI Camera", result);
        int key = cv::waitKey(1);
        if (key == 'q' || key == 27) break;
        if (key == 'r' || key == 'R') target = TargetColor::Red;
        if (key == 'b' || key == 'B') target = TargetColor::Blue;
    }
    return 0;
}