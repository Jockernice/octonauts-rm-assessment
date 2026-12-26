#include <opencv2/opencv.hpp>
#include <algorithm>
#include <iostream>
#include <cstdio>
#include <cmath>

using namespace cv;
using namespace std;

struct LightBar {
    cv::Point2f center;
    cv::Point2f top;
    cv::Point2f bottom;
    float length;
};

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

        std::vector<LightBar> bars;

        for (const auto& contour : contours) {
            // 1. 计算面积
            double area = contourArea(contour);
            //if (area < 12000 || area > 50000) continue; // 过滤太小和太大的干扰

            // 2. 获取最小外接矩形
            RotatedRect rect = minAreaRect(contour);
            float width = rect.size.width;
            float height = rect.size.height;

            // 确保长边是 length，短边是 width
            float length = max(width, height);
            float short_side = min(width, height);

            // 3. 计算长宽比
            float ratio = length / short_side;

            // 4. 核心筛选：长宽比必须大于 2.5
            if (ratio > 2.5) {
                Point2f boxPointsArr[4];
                rect.points(boxPointsArr);

                // 找矩形最长边的方向
                float maxEdge = 0.0f;
                Point2f axis;
                for (int i = 0; i < 4; ++i) {
                    Point2f d = boxPointsArr[(i + 1) % 4] - boxPointsArr[i];
                    float len = std::sqrt(d.x * d.x + d.y * d.y);
                    if (len > maxEdge) {
                        maxEdge = len;
                        axis = d;
                    }
                }

                // 与竖直方向的夹角：0°=竖直，90°=水平
                float tilt = std::atan2(std::fabs(axis.x), std::fabs(axis.y))
                             * 180.0f / (float)CV_PI;

                // 超过 30° 认为是平躺/太斜，跳过
                if (tilt > 30.0f) continue;

                // 记录灯条，供后面配对使用
                LightBar bar;
                bar.center = rect.center;
                bar.length = length;

                std::vector<Point2f> sorted(boxPointsArr, boxPointsArr + 4);
                std::sort(sorted.begin(), sorted.end(),
                          [](const Point2f& a, const Point2f& b) {
                              return a.y < b.y;
                          });
                bar.top = (sorted[0] + sorted[1]) * 0.5f;
                bar.bottom = (sorted[2] + sorted[3]) * 0.5f;
                bars.push_back(bar);

                // 画绿色灯条框
                for (int i = 0; i < 4; i++) {
                    line(result, boxPointsArr[i], boxPointsArr[(i + 1) % 4],
                         Scalar(0, 255, 0), 2);
                }

                // 打印信息调试
                cout << "找到灯条! 面积: " << area << ", 长宽比: " << ratio << endl;
            }
        }

        // ===== 把灯条两两配对，标出装甲板 =====
        std::vector<bool> used(bars.size(), false);

        for (size_t i = 0; i < bars.size(); ++i) {
            if (used[i]) continue;

            int best = -1;
            float bestScore = 1e9f;

            for (size_t j = i + 1; j < bars.size(); ++j) {
                if (used[j]) continue;

                float avgLen = (bars[i].length + bars[j].length) * 0.5f;
                float lenDiff = std::fabs(bars[i].length - bars[j].length) / avgLen;
                float dy = std::fabs(bars[i].center.y - bars[j].center.y);
                float dx = std::fabs(bars[i].center.x - bars[j].center.x);

                if (lenDiff > 0.25f) continue;      // 两根灯条长度差太多
                if (dy > avgLen * 0.4f) continue;   // 上下没对齐
                if (dx < avgLen * 0.6f) continue;   // 太近
                if (dx > avgLen * 3.5f) continue;   // 太远

                float score = lenDiff + dy / avgLen;
                if (score < bestScore) {
                    bestScore = score;
                    best = (int)j;
                }
            }

            if (best < 0) continue;
            used[i] = used[best] = true;

            const LightBar* left = &bars[i];
            const LightBar* right = &bars[best];
            if (left->center.x > right->center.x) std::swap(left, right);

            // 用两根灯条的上下端点围成装甲板四边形
            Point armorPts[4] = {
                Point(cvRound(left->top.x), cvRound(left->top.y)),
                Point(cvRound(right->top.x), cvRound(right->top.y)),
                Point(cvRound(right->bottom.x), cvRound(right->bottom.y)),
                Point(cvRound(left->bottom.x), cvRound(left->bottom.y))
            };
            const Point* poly[1] = { armorPts };
            int np[1] = { 4 };
            cv::polylines(result, poly, np, 1, true,
                          Scalar(0, 255, 255), 2, cv::LINE_AA);

            // 装甲板中心位置
            Point2f armorCenter = (left->center + right->center) * 0.5f;
            Point c(cvRound(armorCenter.x), cvRound(armorCenter.y));

            circle(result, c, 4, Scalar(0, 255, 255), -1);
            line(result, Point(c.x - 12, c.y), Point(c.x + 12, c.y),
                 Scalar(0, 0, 255), 2);
            line(result, Point(c.x, c.y - 12), Point(c.x, c.y + 12),
                 Scalar(0, 0, 255), 2);

            putText(result, "ARMOR", Point(c.x - 25, c.y - 12),
                    FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 255), 2);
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