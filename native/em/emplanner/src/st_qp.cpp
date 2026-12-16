/***
 * @Author: dongtaihong 2396203400@qq.com
 * @Date: 2024-06-20 23:56:46
 * @LastEditTime: 2024-06-20 23:56:47
 * @FilePath: /AlgExper/emplanner/src/st_qp.cpp
 * @Description:
 */
#include "../include/st_qp.h"
#include <cmath>
#include <stdexcept>

using namespace std;

//输入接口: upperbound, lowerbound
//输出数据: finalPath_x, finalPath_y
PiecewiseJerkSpeedProblem::PiecewiseJerkSpeedProblem(
    const std::vector<double> ub, const std::vector<double> lb,
    const double delta_s,  //构造函数初始化
    const std::array<double, 3>& x_init) {
  if (ub.size() < 2 || ub.size() != lb.size() ||
      !std::isfinite(delta_s) || delta_s <= 0)
    throw std::invalid_argument("Invalid speed QP grid");
  for (size_t i = 0; i < ub.size(); ++i)
    if (!std::isfinite(ub[i]) || !std::isfinite(lb[i]) || lb[i] > ub[i])
      throw std::invalid_argument("Invalid speed QP bounds");
  for (double x : x_init)
    if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite speed initial state");
  num_of_knots_ = ub.size();

  //起点初始化
  x_init_ = x_init;

  // s点的间隔
  delta_s_ = delta_s;

  //边界初始化
  weight_x_ = 0.0;
  weight_dx_ = 0.0;
  weight_ddx_ = 1.0;
  weight_dddx_ = 3.0;
  x_bounds_.clear();
  dx_bounds_.clear();
  ddx_bounds_.clear();
  for (int i = 0; i < num_of_knots_; ++i) {
    x_bounds_.push_back(std::make_pair(lb.at(i), ub.at(i)));
    dx_bounds_.push_back(std::make_pair(0, 30));
    ddx_bounds_.push_back(std::make_pair(-6.0, 4.0));
  }
  dddx_bound_ = std::move(std::make_pair(-4.0, 4.0));

  // 参考线
  has_x_ref_ = true;
  weight_x_ref_ = 100.0;

  // 参考速度项
  dx_ref_ = 20.0;
  has_dx_ref_ = true;
  weight_dx_ref_ = 100.0;

  // 曲率惩罚项
  penalty_dx_.resize(num_of_knots_, 0.0);

  //终点初始化
  has_end_state_ref_ = true;
  weight_end_state_ = {10000.0, 10.0, 1.0};

  // TODO：参考线x_ref_更新\曲率惩罚项penalty_dx_更新\速度dx_bound_更新
}

//求解各矩阵获取
OSQPData* PiecewiseJerkSpeedProblem::FormulateProblem() {
  // calculate kernel
  std::vector<c_float> P_data;
  std::vector<c_int> P_indices;
  std::vector<c_int> P_indptr;
  CalculateKernel(&P_data, &P_indices, &P_indptr);

  // calculate affine constraints
  std::vector<c_float> A_data;
  std::vector<c_int> A_indices;
  std::vector<c_int> A_indptr;
  std::vector<c_float> lower_bounds;
  std::vector<c_float> upper_bounds;
  CalculateAffineConstraint(&A_data, &A_indices, &A_indptr, &lower_bounds,
                            &upper_bounds);

  // calculate offset
  std::vector<c_float> q;
  CalculateOffset(&q);

  OSQPData* data = reinterpret_cast<OSQPData*>(c_malloc(sizeof(OSQPData)));

  size_t kernel_dim = 3 * num_of_knots_;
  size_t num_affine_constraint = lower_bounds.size();

  data->n = kernel_dim;             // A矩阵行维度
  data->m = num_affine_constraint;  // A矩阵列维度

  // CalculateKernel already produces upper-triangular CSC storage.
  data->P = csc_matrix(kernel_dim, kernel_dim, P_data.size(),
                                   CopyData(P_data), CopyData(P_indices),
                                   CopyData(P_indptr));

  data->q = CopyData(q);
  data->A =
      csc_matrix(num_affine_constraint, kernel_dim, A_data.size(),
                 CopyData(A_data), CopyData(A_indices), CopyData(A_indptr));
  data->l = CopyData(lower_bounds);
  data->u = CopyData(upper_bounds);
  return data;
}

bool PiecewiseJerkSpeedProblem::Optimize(
    std::vector<TrajectoryPoint>& qp_path) {
  x_.clear(); dx_.clear(); ddx_.clear();
  if (qp_path.size() != num_of_knots_ ||
      x_init_[0] < x_bounds_[0].first || x_init_[0] > x_bounds_[0].second ||
      x_init_[1] < dx_bounds_[0].first || x_init_[1] > dx_bounds_[0].second ||
      x_init_[2] < ddx_bounds_[0].first || x_init_[2] > ddx_bounds_[0].second) {
    qp_path.clear();
    return false;
  }
  auto now = std::chrono::system_clock::now();
  auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      now.time_since_epoch());
  x_ref_.clear();
  for (auto point : qp_path) {
    x_ref_.push_back(point.frenet_info.s);
  }
  std::array<double, 3> end_point = {qp_path.back().frenet_info.s, terminal_speed_ref_, 0.0};
  end_state_ref_ = std::move(end_point);
  OSQPData* data = FormulateProblem();

  OSQPSettings* settings = SolverDefaultSettings();
  settings->max_iter = max_iter_;

  OSQPWorkspace* osqp_work = nullptr;
  osqp_work = osqp_setup(data, settings);

  if (!osqp_work) {
    FreeData(data); c_free(settings); qp_path.clear();
    return false;
  }

  // osqp_setup(&osqp_work, data, settings);
  osqp_solve(osqp_work);

  auto status = osqp_work->info->status_val;
  cout << status << endl;
  // if(status == -3) exit(1);

  if (status < 0 || (status != 1 && status != 2)) {
    cout << "failed optimization status:\t" << osqp_work->info->status << endl;
    osqp_cleanup(osqp_work);
    FreeData(data);
    c_free(settings);
    qp_path.clear();
    return false;
  } else if (osqp_work->solution == nullptr || osqp_work->solution->x == nullptr) {
    cout << "The solution from OSQP is nullptr" << endl;
    osqp_cleanup(osqp_work);
    FreeData(data);
    c_free(settings);
    qp_path.clear();
    return false;
  }

  // extract primal results
  x_.resize(num_of_knots_);
  dx_.resize(num_of_knots_);
  ddx_.resize(num_of_knots_);

  for (size_t i = 0; i < num_of_knots_; ++i) {
    x_.at(i) = osqp_work->solution->x[i] / scale_factor_[0];
    dx_.at(i) = osqp_work->solution->x[i + num_of_knots_] / scale_factor_[1];
    ddx_.at(i) =
        osqp_work->solution->x[i + 2 * num_of_knots_] / scale_factor_[2];
  }

  const double tolerance = 1e-3;
  bool valid = std::abs(x_[0] - x_init_[0]) <= tolerance &&
               std::abs(dx_[0] - x_init_[1]) <= tolerance &&
               std::abs(ddx_[0] - x_init_[2]) <= tolerance;
  for (size_t i = 0; i < num_of_knots_; ++i) {
    valid = valid && std::isfinite(x_[i]) && std::isfinite(dx_[i]) &&
            std::isfinite(ddx_[i]) &&
            x_[i] >= x_bounds_[i].first - tolerance &&
            x_[i] <= x_bounds_[i].second + tolerance &&
            dx_[i] >= dx_bounds_[i].first - tolerance &&
            dx_[i] <= dx_bounds_[i].second + tolerance &&
            ddx_[i] >= ddx_bounds_[i].first - tolerance &&
            ddx_[i] <= ddx_bounds_[i].second + tolerance;
    if (i > 0) {
      const double jerk = (ddx_[i] - ddx_[i - 1]) / delta_s_;
      const double v_next = dx_[i - 1] +
          0.5 * delta_s_ * (ddx_[i - 1] + ddx_[i]);
      const double s_next = x_[i - 1] + delta_s_ * dx_[i - 1] +
          delta_s_ * delta_s_ * (ddx_[i - 1] / 3.0 + ddx_[i] / 6.0);
      valid = valid && jerk >= dddx_bound_.first - tolerance &&
              jerk <= dddx_bound_.second + tolerance &&
              std::abs(v_next - dx_[i]) <= tolerance &&
              std::abs(s_next - x_[i]) <= tolerance;
    }
  }
  if (valid) {
    for (size_t i = 0; i < num_of_knots_; ++i) {
      qp_path[i].frenet_info.s = x_[i];
      qp_path[i].frenet_info.s_d = qp_path[i].v = dx_[i];
      qp_path[i].frenet_info.s_dd = qp_path[i].a = ddx_[i];
      qp_path[i].t = i * delta_s_;
    }
  } else {
    qp_path.clear(); x_.clear(); dx_.clear(); ddx_.clear();
  }

  // Cleanup
  osqp_cleanup(osqp_work);
  FreeData(data);
  c_free(settings);

  auto end_time = std::chrono::system_clock::now();
  auto end_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
      end_time.time_since_epoch());
  cout << "speed qp time cost: " << end_time_ms.count() - now_ms.count()
       << endl;
  return valid;
}

/*******************************************************************************
 *
 * 1、计算 Hessian 矩阵
 *
 * *****************************************************************************/
void PiecewiseJerkSpeedProblem::CalculateKernel(std::vector<c_float>* P_data,
                                                std::vector<c_int>* P_indices,
                                                std::vector<c_int>* P_indptr) {
  const int n = static_cast<int>(num_of_knots_);
  const int kNumParam = 3 * n;
  const int kNumValue = 4 * n - 1;
  std::vector<std::vector<std::pair<c_int, c_float>>> columns;
  columns.resize(kNumParam);
  int value_index = 0;

  // x(i)^2 * w_x_ref
  for (int i = 0; i < n - 1; ++i) {
    columns[i].emplace_back(i, weight_x_ref_);
    ++value_index;
  }
  // x(n-1)^2 * (w_x_ref + w_end_x)
  columns[n - 1].emplace_back(n - 1, weight_x_ref_ + weight_end_state_[0]);
  ++value_index;

  // x(i)'^2 * (w_dx_ref + penalty_dx)
  for (int i = 0; i < n - 1; ++i) {
    columns[n + i].emplace_back(n + i, weight_dx_ref_ + penalty_dx_[i]);
    ++value_index;
  }
  // x(n-1)'^2 * (w_dx_ref + penalty_dx + w_end_dx)
  columns[2 * n - 1].emplace_back(
      2 * n - 1, weight_dx_ref_ + penalty_dx_[n - 1] + weight_end_state_[1]);
  ++value_index;

  auto delta_s_square = delta_s_ * delta_s_;
  // x(i)''^2 * (w_ddx + 2 * w_dddx / delta_s^2)
  columns[2 * n].emplace_back(2 * n,
                              weight_ddx_ + weight_dddx_ / delta_s_square);
  ++value_index;

  for (int i = 1; i < n - 1; ++i) {
    columns[2 * n + i].emplace_back(
        2 * n + i, weight_ddx_ + 2.0 * weight_dddx_ / delta_s_square);
    ++value_index;
  }

  columns[3 * n - 1].emplace_back(
      3 * n - 1,
      weight_ddx_ + weight_dddx_ / delta_s_square + weight_end_state_[2]);
  ++value_index;

  // -2 * w_dddx / delta_s^2 * x(i)'' * x(i + 1)''
  for (int i = 0; i < n - 1; ++i) {
    // P is stored in upper-triangular CSC form. The outer factor of 2
    // below already accounts for OSQP's 0.5*x'P*x convention.
    columns[2 * n + i + 1].emplace_back(2 * n + i,
                                    -weight_dddx_ / delta_s_square);
    ++value_index;
  }

  // CHECK_EQ(value_index, kNumValue);

  int ind_p = 0;
  for (int i = 0; i < kNumParam; ++i) {
    std::sort(columns[i].begin(), columns[i].end());
    P_indptr->push_back(ind_p);
    for (const auto& row_data_pair : columns[i]) {
      P_data->push_back(row_data_pair.second * 2.0);
      P_indices->push_back(row_data_pair.first);
      ++ind_p;
    }
  }
  P_indptr->push_back(ind_p);
}

/*******************************************************************************
 * g矩阵
 * 目标函数中的 (l-l_ref)^2 = l^2 - 2*l_ref*l + l_ref^2
 * l_ref^2是个非负实数，对梯度没贡献可以忽略，g矩阵中就只剩下 -2*l_ref*l
 *
 * *****************************************************************************/
void PiecewiseJerkSpeedProblem::CalculateOffset(std::vector<c_float>* q) {
  const int n = static_cast<int>(num_of_knots_);
  const int kNumParam = 3 * n;
  q->resize(kNumParam);
  for (int i = 0; i < n; ++i) {
    if (has_x_ref_) {
      q->at(i) += -2.0 * weight_x_ref_ * x_ref_[i];
    }
    if (has_dx_ref_) {
      const double reference = dx_ref_profile_.empty() ? dx_ref_ : dx_ref_profile_.at(i);
      q->at(n + i) += -2.0 * weight_dx_ref_ * reference;
    }
  }

  if (has_end_state_ref_) {
    q->at(n - 1) += -2.0 * weight_end_state_[0] * end_state_ref_[0];
    q->at(2 * n - 1) += -2.0 * weight_end_state_[1] * end_state_ref_[1];
    q->at(3 * n - 1) += -2.0 * weight_end_state_[2] * end_state_ref_[2];
  }
}

/*******************************************************************************
 *
 * 计算约束条件的 A 矩阵  和上下边界 lower_bounds    upper_bounds
 *
 * *****************************************************************************/
void PiecewiseJerkSpeedProblem::CalculateAffineConstraint(
    std::vector<c_float>* A_data, std::vector<c_int>* A_indices,
    std::vector<c_int>* A_indptr, std::vector<c_float>* lower_bounds,
    std::vector<c_float>* upper_bounds) {
  // 3N个    上下界约束
  // 3(N-1)  连续性约束
  // 3个     初始约束
  const int n = static_cast<int>(num_of_knots_);
  const int num_of_variables = 3 * n;  // 决策变量个数
  const int num_of_constraints =
      num_of_variables + 3 * (n - 1) + 3;  // 约束条件的个数
  lower_bounds->resize(num_of_constraints);
  upper_bounds->resize(num_of_constraints);

  std::vector<std::vector<std::pair<c_int, c_float>>> variables(
      num_of_variables);

  int constraint_index = 0;

  // set x, x', x'' bounds
  for (int i = 0; i < num_of_variables; ++i) {
    if (i < n) {
      variables[i].emplace_back(constraint_index, 1.0);
      lower_bounds->at(constraint_index) =
          x_bounds_[i].first * scale_factor_[0];
      upper_bounds->at(constraint_index) =
          x_bounds_[i].second * scale_factor_[0];
    } else if (i < 2 * n) {
      variables[i].emplace_back(constraint_index, 1.0);

      lower_bounds->at(constraint_index) =
          dx_bounds_[i - n].first * scale_factor_[1];
      upper_bounds->at(constraint_index) =
          dx_bounds_[i - n].second * scale_factor_[1];
    } else {
      variables[i].emplace_back(constraint_index, 1.0);
      lower_bounds->at(constraint_index) =
          ddx_bounds_[i - 2 * n].first * scale_factor_[2];
      upper_bounds->at(constraint_index) =
          ddx_bounds_[i - 2 * n].second * scale_factor_[2];
    }
    ++constraint_index;
  }

  // x" 加速度约束
  // x(i->i+1)''' = (x(i+1)'' - x(i)'') / delta_s
  for (int i = 0; i + 1 < n; ++i) {
    variables[2 * n + i].emplace_back(constraint_index, -1.0);
    variables[2 * n + i + 1].emplace_back(constraint_index, 1.0);
    lower_bounds->at(constraint_index) =
        dddx_bound_.first * delta_s_ * scale_factor_[2];
    upper_bounds->at(constraint_index) =
        dddx_bound_.second * delta_s_ * scale_factor_[2];
    ++constraint_index;
  }

  // x' 速度连续性约束
  // x(i+1)' - x(i)' -  0.5*delta_s *x(i)'' -  0.5*delta_s *x(i+1)'' = 0
  for (int i = 0; i + 1 < n; ++i) {
    variables[n + i].emplace_back(constraint_index, -1.0 * scale_factor_[2]);
    variables[n + i + 1].emplace_back(constraint_index, 1.0 * scale_factor_[2]);
    variables[2 * n + i].emplace_back(constraint_index,
                                      -0.5 * delta_s_ * scale_factor_[1]);
    variables[2 * n + i + 1].emplace_back(constraint_index,
                                          -0.5 * delta_s_ * scale_factor_[1]);
    lower_bounds->at(constraint_index) = 0.0;
    upper_bounds->at(constraint_index) = 0.0;
    ++constraint_index;
  }

  // x 位置连续性约束
  // x(i+1) =  x(i) + delta_s * x(i)' + 1/3* delta_s^2 * x(i)'' + 1/6*
  // delta_s^2
  // * x(i+1)''
  auto delta_s_sq_ = delta_s_ * delta_s_;
  for (int i = 0; i + 1 < n; ++i) {
    variables[i].emplace_back(constraint_index,
                              -1.0 * scale_factor_[1] * scale_factor_[2]);
    variables[i + 1].emplace_back(constraint_index,
                                  1.0 * scale_factor_[1] * scale_factor_[2]);
    variables[n + i].emplace_back(
        constraint_index, -delta_s_ * scale_factor_[0] * scale_factor_[2]);
    variables[2 * n + i].emplace_back(
        constraint_index,
        -delta_s_sq_ / 3.0 * scale_factor_[0] * scale_factor_[1]);
    variables[2 * n + i + 1].emplace_back(
        constraint_index,
        -delta_s_sq_ / 6.0 * scale_factor_[0] * scale_factor_[1]);
    lower_bounds->at(constraint_index) = 0.0;
    upper_bounds->at(constraint_index) = 0.0;
    ++constraint_index;
  }

  // 初始状态约束
  // constrain on x_init、x'_init、x"_init
  variables[0].emplace_back(constraint_index, 1.0);
  lower_bounds->at(constraint_index) = x_init_[0] * scale_factor_[0];
  upper_bounds->at(constraint_index) = x_init_[0] * scale_factor_[0];
  ++constraint_index;

  variables[n].emplace_back(constraint_index, 1.0);
  lower_bounds->at(constraint_index) = x_init_[1] * scale_factor_[1];
  upper_bounds->at(constraint_index) = x_init_[1] * scale_factor_[1];
  ++constraint_index;

  variables[2 * n].emplace_back(constraint_index, 1.0);
  lower_bounds->at(constraint_index) = x_init_[2] * scale_factor_[2];
  upper_bounds->at(constraint_index) = x_init_[2] * scale_factor_[2];
  ++constraint_index;

  int ind_p = 0;
  for (int i = 0; i < num_of_variables; ++i) {
    A_indptr->push_back(ind_p);
    for (const auto& variable_nz : variables[i]) {
      A_data->push_back(variable_nz.second);

      A_indices->push_back(variable_nz.first);
      ++ind_p;
    }
  }
  A_indptr->push_back(ind_p);
}

void PiecewiseJerkSpeedProblem::FreeData(
    OSQPData* data) {  //释放 OSQPData 结构体中动态分配的内存。
  c_free(data->q);
  c_free(data->l);
  c_free(data->u);
  csc_spfree(data->P);
  csc_spfree(data->A);
  c_free(data);
}

OSQPSettings* PiecewiseJerkSpeedProblem::SolverDefaultSettings() {
  // Define Solver default settings
  OSQPSettings* settings =
      reinterpret_cast<OSQPSettings*>(c_malloc(sizeof(OSQPSettings)));
  osqp_set_default_settings(settings);
  // A small acceleration residual is divided by dt in the jerk check. Use
  // tighter solver tolerances than the physical 1e-3 acceptance tolerance.
  settings->eps_abs = 1e-6;
  settings->eps_rel = 1e-6;
  settings->eps_prim_inf = 1e-5;
  settings->eps_dual_inf = 1e-5;
  settings->polish = true;
  settings->verbose = false;
  settings->scaled_termination = true;

  return settings;
}
