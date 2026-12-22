#include <opencv2/opencv.hpp>
#include <iostream>
#include <cstdio>

int main() {
    // 注意把 videoconvert 放在 format=BGR 之前，避免 libcamerasrc 协商失败
    std::string pipeline =
        "libcamerasrc ! video/x-raw,width=640,height=480 ! "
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
        cv::putText(frame, text,
                    cv::Point(10, 30),              // 左上角位置
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.8,                            // 字号
                    cv::Scalar(255, 0, 0),          // 绿色 (BGR)
                    2,                              // 线宽
                    cv::LINE_AA);

        cv::imshow("CSI Camera", frame);
        if (cv::waitKey(1) == 'q') break;
    }
    return 0;
}