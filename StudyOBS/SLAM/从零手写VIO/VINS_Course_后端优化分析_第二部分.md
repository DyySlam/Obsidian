

> **文档目标**：深入分析VINS_Course的非线性优化和边缘化技术，理解现代VIO系统的核心实现。

---

## 5. 非线性优化理论基础

### 5.1 优化问题建模

**目标函数**：

```Plaintext
min  Σ||r_IMU||²_{P_IMU⁻¹} + Σ||r_visual||²_{P_visual⁻¹} + ||r_prior||²_{P_prior⁻¹}
```

**变量向量**：

```Plaintext
x = [P₀, V₀, q₀, b_a₀, b_g₀, ..., Pₙ, Vₙ, qₙ, b_aₙ, b_gₙ, λ₁, ..., λₘ]ᵀ
```

### 5.2 Ceres Solver框架使用

在`estimator.cpp:optimization()`中的构建过程：

```C++
void Estimator::optimization() {
    ceres::Problem problem;
    
    // 1. 添加参数块
    for (int i = 0; i < frame_count + 1; i++) {
        problem.AddParameterBlock(para_Pose[i], SIZE_POSE);
        problem.AddParameterBlock(para_SpeedBias[i], SIZE_SPEEDBIAS);
    }
    
    // 2. 设置局部参数化（四元数）
    for (int i = 0; i < frame_count + 1; i++) {
        ceres::LocalParameterization *local_parameterization = new PoseLocalParameterization();
        problem.SetParameterization(para_Pose[i], local_parameterization);
    }
    
    // 3. 添加残差块（IMU）
    for (auto &it : all_image_frame) {
        if (it.second.pre_integration == nullptr) continue;
        
        IMUFactor* imu_factor = new IMUFactor(
            it.second.pre_integration, 
            Ps[WINDOW_SIZE], Vs[WINDOW_SIZE], Rs[WINDOW_SIZE],
            Bas[WINDOW_SIZE], Bgs[WINDOW_SIZE]
        );
        
        problem.AddResidualBlock(
            imu_factor, NULL,
            para_Pose[WINDOW_SIZE], para_SpeedBias[WINDOW_SIZE],
            para_Pose[it.first], para_SpeedBias[it.first]
        );
    }
    
    // 4. 添加残差块（视觉）
    addVisualFactor(problem);
    
    // 5. 求解
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_SCHUR;
    options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
    options.max_num_iterations = NUM_ITERATIONS;
    options.max_solver_time_in_seconds = 0.04;
    
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
}
```

### 5.3 IMU残差因子详细实现

在`imuFactor.h:IMUFactor`类中：

```C++
class IMUFactor : public ceres::SizedCostFunction<15, 7, 9, 7, 9> {
public:
    virtual bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const {
        // 参数解析
        Eigen::Vector3d Pi(parameters[0][0], parameters[0][1], parameters[0][2]);
        Eigen::Quaterniond Qi(parameters[0][6], parameters[0][3], parameters[0][4], parameters[0][5]);
        // ... 其他参数解析
        
        // 残差计算
        Eigen::Map<Eigen::Matrix<double, 15, 1>> residual(residuals);
        
        residual.block<3, 1>(0, 0) = Qi.inverse() * (Pj - Pi - Vi * dt_i_j - 0.5 * g * dt_i_j * dt_i_j) 
                                - pre_integration->delta_p;
        residual.block<3, 1>(3, 0) = Qi.inverse() * (Vj - Vi - g * dt_i_j) 
                                - pre_integration->delta_v;
        residual.block<3, 1>(6, 0) = 2 * (pre_integration->delta_q.inverse() * Qi.inverse() * Qj).vec();
        residual.block<3, 1>(9, 0) = Baj - Bai;
        residual.block<3, 1>(12, 0) = Bgj - Bgi;
        
        // 雅可比计算
        if (jacobians) {
            if (jacobians[0]) {
                // 对第i帧位姿的雅可比
                Eigen::Map<Eigen::Matrix<double, 15, 7, Eigen::RowMajor>> jacobian_pose_i(jacobians[0]);
                jacobian_pose_i.setZero();
                
                jacobian_pose_i.block<3, 6>(0, 0) = -Qi.inverse().toRotationMatrix() * 
                    Sophus::SO3d::hat(Pj - Pi - Vi * dt_i_j - 0.5 * g * dt_i_j * dt_i_j);
                jacobian_pose_i.block<3, 6>(3, 0) = -Qi.inverse().toRotationMatrix();
                // ... 更多雅可比项
            }
        }
        
        return true;
    }
};
```

### 5.4 视觉重投影残差

在`projectionFactor.h:ProjectionFactor`类中：

```C++
class ProjectionFactor : public ceres::SizedCostFunction<2, 7, 7, 1> {
public:
    virtual bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const {
        // 参数解析
        Eigen::Vector3d Pi(parameters[0][0], parameters[0][1], parameters[0][2]);
        Eigen::Quaterniond Qi(parameters[0][6], parameters[0][3], parameters[0][4], parameters[0][5]);
        double inv_j = parameters[2][0];
        
        // 3D点重投影
        Eigen::Vector3d pts_camera_i = pts_i * 1.0 / inv_depth_i;
        Eigen::Vector3d pts_imu_i = qic * pts_camera_i + tic;
        Eigen::Vector3d pts_w = Qi * pts_imu_i + Pi;
        Eigen::Vector3d pts_imu_j = Qj.inverse() * (pts_w - Pj);
        Eigen::Vector3d pts_camera_j = qic.inverse() * (pts_imu_j - tic);
        
        // 归一化平面投影
        double dep_j = pts_camera_j.z();
        Eigen::Vector2d uv = pts_camera_j.head<2>() / dep_j;
        
        // 残差计算
        residuals[0] = (uv.x() - obs_uv.x()) * focal_length / dep_j;
        residuals[1] = (uv.y() - obs_uv.y()) * focal_length / dep_j;
        
        // 雅可比计算
        if (jacobians) {
            // 对位姿的雅可比计算...
        }
        
        return true;
    }
};
```

---

## 6. 边缘化技术深度分析

### 6.1 边缘化数学原理

**Schur补推导**：

给定线性系统：

```Plaintext
| H_aa  H_ab | | δa | = | b_a |
| H_ba  H_bb | | δb |   | b_b |
```

消去变量 `δa`：

```Plaintext
H̃ = H_bb - H_ba * H_aa⁻¹ * H_ab  // Schur补
b̃ = b_b - H_ba * H_aa⁻¹ * b_a
```

**信息等价性**： 边缘化后的系统与原系统在变量 `δb` 上的信息完全等价。

### 6.2 边缘化实现细节

在`marginalizationFactor.h`中：

```C++
void MarginalizationInfo::marginalize() {
    // 1. 构建参数块映射
    int n = parameter_block_size.size();
    int m = keep_block_size.size();
    
    // 2. 构建信息矩阵
    Eigen::MatrixXd A(n, n);
    Eigen::VectorXd b(n);
    
    for (auto &factor : factors) {
        // 计算每个因子的雅可比
        factor->Evaluate(x.data(), r.data(), J.data());
        
        A += J.transpose() * Weight * J;
        b += J.transpose() * Weight * r;
    }
    
    // 3. 分块
    Eigen::MatrixXd Amm = A.topLeftCorner(m, m);
    Eigen::MatrixXd Amr = A.topRightCorner(m, n - m);
    Eigen::MatrixXd Arm = Amr.transpose();
    Eigen::MatrixXd Arr = A.bottomRightCorner(n - m, n - m);
    
    Eigen::VectorXd bm = b.head(m);
    Eigen::VectorXd br = b.tail(n - m);
    
    // 4. 计算Schur补
    Eigen::MatrixXd Arr_inv = Arr.inverse();
    Eigen::MatrixXd Hmm = Amm - Amr * Arr_inv * Arm;
    Eigen::VectorXd hmm = bm - Amr * Arr_inv * br;
    
    // 5. 存储边缘化信息
    linearized_jacobians = Hmm.sqrt();
    linearized_residuals = Hmm.inverse() * hmm;
}
```

### 6.3 先验残差因子

边缘化后的先验信息作为新的残差因子加入优化：

```C++
class MarginalizationFactor : public ceres::CostFunction {
public:
    virtual bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const {
        // 计算残差：r = J (x - x₀) + r₀
        for (int i = 0; i < n; i++) {
            double x_diff = parameters[i][0] - x0[i];
            residual[i] = linearized_residuals[i];
            for (int j = 0; j < n; j++) {
                residual[i] += linearized_jacobians(i, j) * x_diff;
            }
        }
        
        // 雅可比就是存储的雅可比矩阵
        if (jacobians) {
            for (int i = 0; i < n; i++) {
                if (jacobians[i]) {
                    Eigen::Map<Eigen::MatrixXd> jacobian(jacobians[i], 1, 1);
                    jacobian = linearized_jacobians.col(i);
                }
            }
        }
        
        return true;
    }
};
```

### 6.4 数值稳定性保证

**条件数监控**：

```C++
double conditionNumber = matrix_condition_number(A);
if (conditionNumber > 1e12) {
    // 矩阵病态，需要正则化
    A += 1e-6 * Eigen::MatrixXd::Identity(A.rows(), A.cols());
}
```

**伪逆计算**：

```C++
// 使用SVD分解计算伪逆
Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
Eigen::VectorXd inv_singular_values = svd.singularValues();
for (int i = 0; i < inv_singular_values.size(); i++) {
    if (inv_singular_values(i) > 1e-8) {
        inv_singular_values(i) = 1.0 / inv_singular_values(i);
    } else {
        inv_singular_values(i) = 0;
    }
}
Eigen::MatrixXd A_inv = svd.matrixV() * inv_singular_values.asDiagonal() * svd.matrixU().transpose();
```

---

## 7. 优化结果评估和验证

### 7.1 收敛性判断

```C++
bool checkConvergence() {
    // 1. 位移变化
    double delta_p = (current_pose.head<3>() - last_pose.head<3>()).norm();
    
    // 2. 姿态变化
    double delta_q = (current_pose.tail<4>() - last_pose.tail<4>()).norm();
    
    // 3. 速度变化
    double delta_v = (current_velocity - last_velocity).norm();
    
    // 4. 残差变化
    double residual_change = abs(current_cost - last_cost) / last_cost;
    
    return (delta_p < 1e-4 && delta_q < 1e-4 && delta_v < 1e-4 && residual_change < 1e-6);
}
```

### 7.2 异常检测和恢复

```C++
class OptimizationValidator {
public:
    bool validateOptimization(const ceres::Solver::Summary &summary) {
        // 1. 收敛检查
        if (!summary.IsSolutionUsable()) return false;
        
        // 2. 梯度检查
        if (summary.final_cost > 1e6) return false;
        
        // 3. 参数合理性检查
        for (int i = 0; i < frame_count + 1; i++) {
            if (!isValidPose(para_Pose[i])) return false;
            if (!isValidVelocity(para_SpeedBias[i])) return false;
        }
        
        return true;
    }
    
private:
    bool isValidPose(const double *pose) {
        Eigen::Map<const Eigen::Vector3d> p(pose);
        Eigen::Map<const Eigen::Quaterniond> q(pose + 3);
        
        return p.allFinite() && q.coeffs().allFinite() && abs(q.norm() - 1.0) < 1e-3;
    }
};
```

---

## 8. 性能分析和工程实践

### 8.1 计算复杂度分析

|   |   |   |
|---|---|---|
|操作|复杂度|实际耗时|
|雅可比计算|O(N×F)|10-20ms|
|Hessian构建|O(F²)|5-10ms|
|Schur补分解|O(N³)|5-15ms|
|线性求解|O(P³)|10-30ms|

其中：N=窗口帧数，F=特征点数，P=总变量数

### 8.2 内存优化策略

**缓存优化**：

```C++
// 数据局部性优化
class alignas(32) OptimizerState {
    double poses[WINDOW_SIZE + 1][7];      // 连续存储
    double velocities[WINDOW_SIZE + 1][3];
    double biases[WINDOW_SIZE + 1][6];
};
```

**预分配策略**：

```C++
// 避免动态分配
residuals.reserve(MAX_FEATURES);
jacobians.reserve(MAX_FEATURES * MAX_STATE_DIM);
```

### 8.3 数值稳定性保证

**多重检查机制**：

1. 数据有效性检查
    
2. 几何一致性验证
    
3. 矩阵条件数监控
    
4. 收敛性确认
    

**鲁棒性增强**：

- 异常值检测和剔除
    
- 权重自适应调整
    
- 正则化项引入
    
- 数值稳定的矩阵操作
    

---

## 9. 总结

### 技术特点

1. **数学严谨性**：完整的VIO数学建模和推导
    
2. **工程实用性**：实时性能保证和数值稳定性
    
3. **模块化设计**：清晰的代码结构便于维护
    
4. **鲁棒性**：多重异常检测和恢复机制
    

### 核心算法价值

- **预积分技术**：避免了每次优化都重新计算IMU积分
    
- **边缘化策略**：保持了历史信息同时控制计算复杂度
    
- **紧耦合优化**：充分融合视觉和惯性信息
    
- **滑动窗口**：平衡了精度和效率
    

这套后端优化系统代表了现代VIO算法的工程实现典范，为理解和改进相关技术提供了完整的参考。