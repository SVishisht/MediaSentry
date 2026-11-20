#include "mediasentry/ml/model.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <set>

#include "mediasentry/core/error.hpp"
#include "mediasentry/core/version.hpp"

namespace mediasentry {

const std::array<const char*, kClassCount> kKnownClasses = {"usable", "blurry", "underexposed",
                                                            "overexposed", "black_frame"};

namespace {

[[noreturn]] void model_error(const std::string& source, const std::string& msg) {
  throw Error(ErrorCategory::Model, "invalid model " + source + ": " + msg);
}

const nlohmann::json& require(const nlohmann::json& j, const char* key, const std::string& source) {
  const auto it = j.find(key);
  if (it == j.end()) model_error(source, std::string("missing key '") + key + "'");
  return *it;
}

std::string require_string(const nlohmann::json& j, const char* key, const std::string& source) {
  const nlohmann::json& v = require(j, key, source);
  if (!v.is_string()) model_error(source, std::string("'") + key + "' must be a string");
  return v.get<std::string>();
}

// Reads an array of exactly `n` finite numbers.
void read_numbers(const nlohmann::json& v, const std::string& name, std::size_t n, double* out,
                  const std::string& source) {
  if (!v.is_array()) model_error(source, "'" + name + "' must be an array");
  if (v.size() != n)
    model_error(source, "'" + name + "' has " + std::to_string(v.size()) + " values, expected " +
                            std::to_string(n));
  for (std::size_t i = 0; i < n; ++i) {
    if (!v[i].is_number())
      model_error(source, "'" + name + "[" + std::to_string(i) + "]' is not a number "
                          "(NaN and Infinity are not valid model parameters)");
    const double d = v[i].get<double>();
    if (!std::isfinite(d))
      model_error(source, "'" + name + "[" + std::to_string(i) + "]' is not finite");
    out[i] = d;
  }
}

}  // namespace

void stable_softmax(const double* logits, int n, double* out) {
  if (n <= 0) return;
  double max_logit = logits[0];
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(logits[i]))
      throw Error(ErrorCategory::Internal, "non-finite logit in softmax");
    max_logit = std::max(max_logit, logits[i]);
  }
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    out[i] = std::exp(logits[i] - max_logit);  // in (0, 1]; the max term is exactly 1
    sum += out[i];
  }
  for (int i = 0; i < n; ++i) out[i] /= sum;  // sum >= 1, never zero
}

Model Model::load(const std::string& path) {
  namespace fs = std::filesystem;
  const std::string source = "'" + path + "'";
  std::error_code ec;
  if (path.empty()) throw Error(ErrorCategory::Model, "no model path given (use --model)");
  if (!fs::exists(path, ec) || ec)
    throw Error(ErrorCategory::Model, "model file not found: " + source +
                                          " (train one with scripts/train.sh)");
  if (fs::is_directory(path, ec))
    throw Error(ErrorCategory::Model, "model path " + source + " is a directory");
  std::ifstream in(path, std::ios::binary);
  if (!in) throw Error(ErrorCategory::Model, "cannot read model file " + source);
  nlohmann::json j;
  try {
    in >> j;
  } catch (const nlohmann::json::exception& e) {
    model_error(source, std::string("not valid JSON (") + e.what() + ")");
  }
  return from_json(j, source);
}

Model Model::from_json(const nlohmann::json& j, const std::string& source) {
  if (!j.is_object()) model_error(source, "top level must be a JSON object");
  const std::string schema = require_string(j, "schema", source);
  if (schema != kModelSchemaVersion)
    model_error(source, "schema is '" + schema + "', this build reads '" + kModelSchemaVersion +
                            "'; re-export the model with a matching mediasentry_ml version");
  const std::string type = require_string(j, "model_type", source);
  if (type != "multinomial_logistic_regression")
    model_error(source, "model_type '" + type + "' is not supported");
  const std::string feature_schema = require_string(j, "feature_schema", source);
  if (feature_schema != kFeatureSchemaVersion)
    model_error(source, "feature_schema is '" + feature_schema + "', this build extracts '" +
                            kFeatureSchemaVersion + "'; retrain the model with this build");

  Model m;
  m.model_version_ = require_string(j, "model_version", source);
  if (m.model_version_.empty()) model_error(source, "'model_version' must not be empty");

  const nlohmann::json& names = require(j, "feature_names", source);
  if (!names.is_array()) model_error(source, "'feature_names' must be an array");
  if (names.size() != static_cast<std::size_t>(kFeatureCount))
    model_error(source, "model has " + std::to_string(names.size()) + " features, " +
                            kFeatureSchemaVersion + " has " + std::to_string(kFeatureCount));
  for (int i = 0; i < kFeatureCount; ++i) {
    const auto idx = static_cast<std::size_t>(i);
    if (!names[idx].is_string() || names[idx].get<std::string>() != kFeatureNames[idx])
      model_error(source, "feature " + std::to_string(i) + " is " + names[idx].dump() +
                              ", expected \"" + kFeatureNames[idx] + "\" (feature order differs)");
  }

  const nlohmann::json& transforms = require(j, "feature_transforms", source);
  if (!transforms.is_array() || transforms.size() != static_cast<std::size_t>(kFeatureCount))
    model_error(source, "'feature_transforms' must list one transform per feature");
  for (int i = 0; i < kFeatureCount; ++i) {
    const auto idx = static_cast<std::size_t>(i);
    const std::string t = transforms[idx].is_string() ? transforms[idx].get<std::string>() : "";
    if (t == "log1p") m.log1p_[idx] = true;
    else if (t == "identity") m.log1p_[idx] = false;
    else
      model_error(source, "unknown feature transform " + transforms[idx].dump() + " for '" +
                              kFeatureNames[idx] + "' (supported: identity, log1p)");
  }

  const nlohmann::json& classes = require(j, "classes", source);
  if (!classes.is_array()) model_error(source, "'classes' must be an array");
  std::set<std::string> seen;
  for (const auto& c : classes) {
    if (!c.is_string()) model_error(source, "'classes' must contain strings");
    const std::string name = c.get<std::string>();
    if (std::find_if(kKnownClasses.begin(), kKnownClasses.end(),
                     [&](const char* k) { return name == k; }) == kKnownClasses.end())
      model_error(source, "unknown class '" + name + "'");
    if (!seen.insert(name).second) model_error(source, "class '" + name + "' is listed twice");
    m.classes_.push_back(name);
  }
  for (const char* k : kKnownClasses)
    if (seen.count(k) == 0) model_error(source, std::string("class '") + k + "' is missing");
  m.usable_index_ = m.class_index(kUsableClass);

  const nlohmann::json& scaler = require(j, "scaler", source);
  if (!scaler.is_object()) model_error(source, "'scaler' must be an object");
  std::array<double, kFeatureCount> scale{};
  read_numbers(require(scaler, "mean", source), "scaler.mean", kFeatureCount, m.mean_.data(), source);
  read_numbers(require(scaler, "scale", source), "scaler.scale", kFeatureCount, scale.data(), source);
  for (int i = 0; i < kFeatureCount; ++i) {
    const auto idx = static_cast<std::size_t>(i);
    if (!(scale[idx] > 0.0))
      model_error(source, "scaler.scale[" + std::to_string(i) + "] must be > 0");
    m.scale_[idx] = scale[idx];
  }

  const nlohmann::json& coef = require(j, "coefficients", source);
  if (!coef.is_array() || coef.size() != static_cast<std::size_t>(kClassCount))
    model_error(source, "'coefficients' must have one row per class (" +
                            std::to_string(kClassCount) + ")");
  for (int k = 0; k < kClassCount; ++k) {
    const auto idx = static_cast<std::size_t>(k);
    read_numbers(coef[idx], "coefficients[" + std::to_string(k) + "]", kFeatureCount,
                 m.coef_[idx].data(), source);
  }
  read_numbers(require(j, "intercepts", source), "intercepts", kClassCount, m.intercept_.data(),
               source);
  return m;
}

int Model::class_index(const std::string& name) const {
  for (std::size_t i = 0; i < classes_.size(); ++i)
    if (classes_[i] == name) return static_cast<int>(i);
  return -1;
}

std::vector<std::string> Model::transforms() const {
  std::vector<std::string> out;
  out.reserve(log1p_.size());
  for (bool b : log1p_) out.emplace_back(b ? "log1p" : "identity");
  return out;
}

std::array<double, kClassCount> Model::logits(const FeatureVector& features) const {
  std::array<double, kFeatureCount> z{};
  for (std::size_t j = 0; j < static_cast<std::size_t>(kFeatureCount); ++j) {
    double x = features[j];
    if (!std::isfinite(x)) throw Error(ErrorCategory::Internal, "non-finite feature value");
    // log1p features are non-negative by definition; the clamp only guards the domain.
    if (log1p_[j]) x = std::log1p(std::max(x, 0.0));
    z[j] = (x - mean_[j]) / scale_[j];  // same operation order as StandardScaler
  }
  std::array<double, kClassCount> out{};
  for (std::size_t k = 0; k < static_cast<std::size_t>(kClassCount); ++k) {
    double acc = 0.0;
    for (std::size_t j = 0; j < static_cast<std::size_t>(kFeatureCount); ++j)
      acc += coef_[k][j] * z[j];
    out[k] = acc + intercept_[k];
  }
  return out;
}

Prediction Model::predict(const FeatureVector& features) const {
  const std::array<double, kClassCount> l = logits(features);
  Prediction p;
  stable_softmax(l.data(), kClassCount, p.probabilities.data());
  p.label = static_cast<int>(std::max_element(l.begin(), l.end()) - l.begin());
  return p;
}

}  // namespace mediasentry
