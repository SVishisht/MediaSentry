// Native inference for the exported classifier (schema "mediasentry.model/1").
//
// The model is a StandardScaler followed by multinomial logistic regression, trained in Python
// (python/mediasentry_ml) and exported as JSON. This class re-implements only the forward pass:
//   x'_j   = transform_j(x_j)                 (identity or log1p, recorded in the model file)
//   z_j    = (x'_j - mean_j) / scale_j
//   logit_k = intercept_k + sum_j coef_kj * z_j
//   p      = softmax(logit)                    (max logit subtracted first)
// tests/cpp/test_model.cpp checks the result against scikit-learn's predict_proba.
#pragma once

#include <array>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "mediasentry/analysis/feature_extractor.hpp"

namespace mediasentry {

inline constexpr int kClassCount = 5;
// The class set of mediasentry.model/1. A model file may list them in any order.
extern const std::array<const char*, kClassCount> kKnownClasses;
inline constexpr const char* kUsableClass = "usable";

struct Prediction {
  int label = 0;                                     // index into Model::classes()
  std::array<double, kClassCount> probabilities{};   // same order as Model::classes()
};

// Numerically stable softmax: subtracts the largest logit before exponentiating, so extreme
// logits cannot overflow. `out` sums to 1 within a few ulp. Non-finite logits are an
// Error(Internal).
void stable_softmax(const double* logits, int n, double* out);

class Model {
 public:
  // Reads and validates a model file. Throws Error(Model) with an actionable message when the
  // file is missing, is not JSON, has the wrong schema or feature-schema version, a different
  // feature list or order, an unknown / missing / duplicate class, wrong matrix shapes, a
  // non-positive scale, or any non-finite parameter.
  static Model load(const std::string& path);
  // Same validation on an already parsed document; `source` names it in error messages.
  static Model from_json(const nlohmann::json& j, const std::string& source);

  Prediction predict(const FeatureVector& features) const;
  // Raw class scores before softmax (used by tests).
  std::array<double, kClassCount> logits(const FeatureVector& features) const;

  const std::string& model_version() const { return model_version_; }
  const std::vector<std::string>& classes() const { return classes_; }
  // Index of the "usable" class in classes().
  int usable_index() const { return usable_index_; }
  // Index of a class name, or -1.
  int class_index(const std::string& name) const;
  // Feature transforms in schema order ("identity" or "log1p").
  std::vector<std::string> transforms() const;

 private:
  Model() = default;
  std::string model_version_;
  std::vector<std::string> classes_;
  int usable_index_ = 0;
  std::array<bool, kFeatureCount> log1p_{};
  std::array<double, kFeatureCount> mean_{};
  std::array<double, kFeatureCount> scale_{};
  std::array<std::array<double, kFeatureCount>, kClassCount> coef_{};
  std::array<double, kClassCount> intercept_{};
};

}  // namespace mediasentry
