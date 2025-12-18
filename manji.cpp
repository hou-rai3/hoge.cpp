#include <iostream>
#include <array>
#include <chrono>
#include <cmath>

// Eigen
#include <Eigen/Dense>

using namespace std;
using namespace Eigen;

/* ===============================
   PIDパラメータ
   =============================== */
constexpr int N = 4;          
constexpr int LOOP = 500000;  

constexpr double Kp = 1.2;
constexpr double Ki = 0.01;
constexpr double Kd = 0.3;

/* ===============================
   標準C++ 配列版 PID
   =============================== */
void pid_array(
    std::array<double, N>& u,
    const std::array<double, N>& e,
    std::array<double, N>& e1,
    std::array<double, N>& e2)
{
    for (int i = 0; i < N; ++i) {
        double dp = e[i] - e1[i];
        double dd = (e[i] - e1[i]) - (e1[i] - e2[i]);
        u[i] += Kp * dp + Ki * e[i] + Kd * dd;
        e2[i] = e1[i]; 
        e1[i] = e[i];
    }
}

/* ===============================
   Eigen Vector4d 版 PID
   =============================== */
void pid_eigen(
    Vector4d& u,
    const Vector4d& e,
    Vector4d& e1,
    Vector4d& e2)
{
    Vector4d dp = e - e1;
    Vector4d dd = (e - e1) - (e1 - e2);
    u += Kp * dp + Ki * e + Kd * dd;
    e2 = e1;
    e1 = e;
}

int main()
{
    /* ---------- 初期化 ---------- */
    std::array<double, N> u_a{}, e_a{}, e1_a{}, e2_a{};
    Vector4d u_e = Vector4d::Zero();
    Vector4d e_e = Vector4d::Zero();
    Vector4d e1_e = Vector4d::Zero();
    Vector4d e2_e = Vector4d::Zero();

    // 入力データ作成
    for (int i = 0; i < N; ++i) { e_a[i] = 1.0; e_e[i] = 1.0; }

    // ウォームアップ
    for (int k = 0; k < 100; ++k) {
        pid_array(u_a, e_a, e1_a, e2_a);
        pid_eigen(u_e, e_e, e1_e, e2_e);
    }

    /* !!! コンパイラ最適化抑止用の変数 !!! */
    volatile double sink = 0;

    /* ---------- 速度比較：標準配列 ---------- */
    auto t1 = chrono::high_resolution_clock::now();
    for (int k = 0; k < LOOP; ++k) {
        pid_array(u_a, e_a, e1_a, e2_a);
        // ループ毎に結果をvolatile変数に書き込むことで、
        // コンパイラに「計算省略不可」と認識させる
        sink = u_a[0]; 
    }
    auto t2 = chrono::high_resolution_clock::now();

    /* ---------- 速度比較：Eigen ---------- */
    auto t3 = chrono::high_resolution_clock::now();
    for (int k = 0; k < LOOP; ++k) {
        pid_eigen(u_e, e_e, e1_e, e2_e);
        sink = u_e[0]; // こちらも同様
    }
    auto t4 = chrono::high_resolution_clock::now();

    /* ---------- 結果出力 ---------- */
    auto time_array = chrono::duration_cast<chrono::microseconds>(t2 - t1).count();
    auto time_eigen = chrono::duration_cast<chrono::microseconds>(t4 - t3).count();

    cout << "=== 実行速度比較 (" << LOOP << " 回ループ) ===\n";
    cout << "Standard : " << time_array << " us\n";
    cout << "Eigen    : " << time_eigen << " us\n\n";

    return 0;
}
