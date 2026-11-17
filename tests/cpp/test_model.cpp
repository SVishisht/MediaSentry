// Model loading/validation, softmax stability and Python/C++ inference parity.
#include <algorithm>
#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "mediasentry/core/error.hpp"
#include "mediasentry/core/version.hpp"
#include "mediasentry/ml/model.hpp"
#include "test_support.hpp"

using namespace mediasentry;

namespace {

nlohmann::json committed_model() { return mstest::load_json(mstest::model_path()); }

void expect_model_error(const nlohmann::json& j, const std::string& fragment) {
  try {
    Model::from_json(j, "'test'");
    FAIL() << "expected a model error mentioning '" << fragment << "'";
  } catch (const Error& e) {
    EXPECT_EQ(e.category(), ErrorCategory::Model);
    EXPECT_NE(std::string(e.what()).find(fragment), std::string::npos) << e.what();
  }
}

}  // namespace

TEST(ModelLoad, CommittedModelLoads) {
  const Model m = Model::load(mstest::model_path());
  EXPECT_FALSE(m.model_version().empty());
  ASSERT_EQ(m.classes().size(), static_cast<std::size_t>(kClassCount));
  EXPECT_EQ(m.classes()[static_cast<std::size_t>(m.usable_index())], "usable");
  EXPECT_EQ(m.transforms()[kLaplacianVar], "log1p");
  EXPECT_EQ(m.transforms()[kLumaMean], "identity");
}

TEST(ModelLoad, MissingFileDirectoryAndGarbageAreModelErrors) {
  for (const std::string& path : {std::string("/nonexistent/model.json"), mstest::media_dir()}) {
    try {
      Model::load(path);
      FAIL() << "expected an error for " << path;
    } catch (const Error& e) {
      EXPECT_EQ(e.category(), ErrorCategory::Model) << e.what();
    }
  }
  const std::string garbage = mstest::temp_path("garbage_model.json");
  mstest::write_file(garbage, {'{', '"', 'a', '"', ':'});
  try {
    Model::load(garbage);
    FAIL() << "expected an error";
  } catch (const Error& e) {
    EXPECT_EQ(e.category(), ErrorCategory::Model);
    EXPECT_NE(std::string(e.what()).find("not valid JSON"), std::string::npos) << e.what();
  }
  // A JSON file with a NaN literal is not valid JSON at all.
  const std::string nan_file = mstest::temp_path("nan_model.json");
  std::string text = committed_model().dump();
  const std::string needle = "\"intercepts\":[";
  const auto pos = text.find(needle);
  ASSERT_NE(pos, std::string::npos);
  text.insert(pos + needle.size(), "NaN,");
  mstest::write_file(nan_file, std::vector<unsigned char>(text.begin(), text.end()));
  EXPECT_THROW(Model::load(nan_file), Error);
}

TEST(ModelLoad, RejectsWrongVersions) {
  nlohmann::json j = committed_model();
  j["schema"] = "mediasentry.model/2";
  expect_model_error(j, "schema is 'mediasentry.model/2'");
  j = committed_model();
  j["feature_schema"] = "features/v2";
  expect_model_error(j, "feature_schema is 'features/v2'");
  j = committed_model();
  j["model_type"] = "random_forest";
  expect_model_error(j, "not supported");
  j = committed_model();
  j.erase("schema");
  expect_model_error(j, "missing key 'schema'");
  expect_model_error(nlohmann::json::array(), "top level");
}

TEST(ModelLoad, RejectsWrongFeatureCountOrderAndTransforms) {
  nlohmann::json j = committed_model();
  j["feature_names"].erase(j["feature_names"].begin());
  expect_model_error(j, "model has 9 features");
  j = committed_model();
  std::swap(j["feature_names"][0], j["feature_names"][1]);
  expect_model_error(j, "feature order differs");
  j = committed_model();
  j["feature_transforms"][3] = "sqrt";
  expect_model_error(j, "unknown feature transform");
  j = committed_model();
  j["feature_transforms"].push_back("identity");
  expect_model_error(j, "one transform per feature");
}

TEST(ModelLoad, RejectsBadClasses) {
  nlohmann::json j = committed_model();
  j["classes"].erase(j["classes"].begin() + 1);
  expect_model_error(j, "class 'blurry' is missing");
  j = committed_model();
  j["classes"][1] = "sparkly";
  expect_model_error(j, "unknown class 'sparkly'");
  j = committed_model();
  j["classes"][1] = "usable";
  expect_model_error(j, "listed twice");
}

TEST(ModelLoad, RejectsBadShapesAndNonFiniteParameters) {
  nlohmann::json j = committed_model();
  j["coefficients"].erase(j["coefficients"].begin());
  expect_model_error(j, "one row per class");
  j = committed_model();
  j["coefficients"][2].push_back(0.5);
  expect_model_error(j, "coefficients[2]' has 11 values");
  j = committed_model();
  j["intercepts"].erase(j["intercepts"].begin());
  expect_model_error(j, "'intercepts' has 4 values");
  j = committed_model();
  j["scaler"]["scale"][4] = 0.0;
  expect_model_error(j, "must be > 0");
  j = committed_model();
  j["scaler"]["mean"].erase(j["scaler"]["mean"].begin());
  expect_model_error(j, "'scaler.mean' has 9 values");
  // nlohmann::json can hold a NaN in memory (it serializes as null); both forms are rejected.
  j = committed_model();
  j["coefficients"][1][3] = std::numeric_limits<double>::quiet_NaN();
  expect_model_error(j, "not finite");
  j = committed_model();
  j["coefficients"][1][3] = nullptr;
  expect_model_error(j, "not a number");
  j = committed_model();
  j["intercepts"][0] = std::numeric_limits<double>::infinity();
  expect_model_error(j, "not finite");
  j = committed_model();
  j["scaler"]["scale"][0] = "1.0";
  expect_model_error(j, "not a number");
}

TEST(ModelLoad, ClassOrderInTheFileIsRespected) {
  nlohmann::json j = committed_model();
  const Model original = Model::from_json(j, "'a'");
  // Swap classes 0 and 3 together with their parameters: predictions must name the same class.
  std::swap(j["classes"][0], j["classes"][3]);
  std::swap(j["coefficients"][0], j["coefficients"][3]);
  std::swap(j["intercepts"][0], j["intercepts"][3]);
  const Model swapped = Model::from_json(j, "'b'");
  FeatureVector f{};
  f[kLaplacianVar] = 900.0;
  f[kTenengradMean] = 7000.0;
  f[kLumaMean] = 0.47;
  f[kLumaStd] = 0.2;
  f[kEdgeDensity] = 0.1;
  f[kEntropy] = 7.0;
  const Prediction a = original.predict(f);
  const Prediction b = swapped.predict(f);
  EXPECT_EQ(original.classes()[static_cast<std::size_t>(a.label)],
            swapped.classes()[static_cast<std::size_t>(b.label)]);
  EXPECT_EQ(swapped.classes()[static_cast<std::size_t>(swapped.usable_index())], "usable");
  EXPECT_NEAR(a.probabilities[0], b.probabilities[3], 1e-15);
}

TEST(Softmax, StableForExtremeLogitsAndSumsToOne) {
  const std::vector<std::vector<double>> cases = {
      {0.0, 0.0, 0.0, 0.0, 0.0},
      {1e4, -1e4, 0.0, 5.0, -5.0},
      {-1e308, -1e308, -1e308, -1e308, -1e308},
      {1e308, 1e308, 0.0, 0.0, 0.0},
      {745.0, 744.0, 743.0, -745.0, 0.0},
      {-800.0, -801.0, -802.0, -803.0, -804.0},
      {1e-300, -1e-300, 0.0, 1e-320, 0.0},
      {36.7, 36.7, 36.7, -36.7, 12.0},
  };
  for (const auto& logits : cases) {
    std::array<double, 5> p{};
    stable_softmax(logits.data(), 5, p.data());
    double sum = 0.0;
    for (double v : p) {
      EXPECT_TRUE(std::isfinite(v));
      EXPECT_GE(v, 0.0);
      EXPECT_LE(v, 1.0);
      sum += v;
    }
    EXPECT_NEAR(sum, 1.0, 1e-12);
    const auto max_logit = std::max_element(logits.begin(), logits.end()) - logits.begin();
    EXPECT_EQ(p[static_cast<std::size_t>(max_logit)], *std::max_element(p.begin(), p.end()));
  }
  std::array<double, 2> two{};
  const double big[2] = {1e308, -1e308};
  stable_softmax(big, 2, two.data());
  EXPECT_DOUBLE_EQ(two[0], 1.0);
  EXPECT_DOUBLE_EQ(two[1], 0.0);
  const double bad[2] = {std::numeric_limits<double>::quiet_NaN(), 0.0};
  EXPECT_THROW(stable_softmax(bad, 2, two.data()), Error);
}

TEST(ModelPredict, ProbabilitiesAreFiniteAndSumToOne) {
  const Model m = Model::load(mstest::model_path());
  FeatureVector zero{};
  FeatureVector huge{};
  huge.fill(1.0);
  huge[kLaplacianVar] = 1e12;
  huge[kTenengradMean] = 1e12;
  huge[kEntropy] = 8.0;
  for (const FeatureVector& f : {zero, huge}) {
    const Prediction p = m.predict(f);
    double sum = 0.0;
    for (double v : p.probabilities) {
      EXPECT_TRUE(std::isfinite(v));
      sum += v;
    }
    EXPECT_NEAR(sum, 1.0, 1e-12);
    EXPECT_GE(p.label, 0);
    EXPECT_LT(p.label, kClassCount);
  }
  FeatureVector bad{};
  bad[kLumaMean] = std::numeric_limits<double>::infinity();
  EXPECT_THROW(m.predict(bad), Error);
}

// The fixture is written by python/mediasentry_ml/make_parity_fixture.py and embeds the model
// it was computed with, so this test is self-contained.
TEST(Parity, MatchesScikitLearnWithin1e9) {
  const nlohmann::json fixture =
      mstest::load_json(mstest::source_dir() + "/tests/fixtures/parity_cases.json");
  ASSERT_EQ(fixture.at("schema"), "mediasentry.parity/1");
  const double tolerance = fixture.at("tolerance").get<double>();
  EXPECT_LE(tolerance, 1e-9);
  const Model m = Model::from_json(fixture.at("model"), "'parity fixture'");
  const auto& cases = fixture.at("cases");
  ASSERT_GE(cases.size(), 200U);
  double max_diff = 0.0;
  std::size_t argmax_mismatches = 0;
  for (const auto& c : cases) {
    FeatureVector f{};
    ASSERT_EQ(c.at("features").size(), static_cast<std::size_t>(kFeatureCount));
    for (std::size_t i = 0; i < f.size(); ++i) f[i] = c.at("features")[i].get<double>();
    const Prediction p = m.predict(f);
    const auto expected = c.at("probabilities").get<std::vector<double>>();
    ASSERT_EQ(expected.size(), static_cast<std::size_t>(kClassCount));
    double sum = 0.0;
    for (std::size_t k = 0; k < expected.size(); ++k) {
      const double d = std::fabs(p.probabilities[k] - expected[k]);
      max_diff = std::max(max_diff, d);
      EXPECT_LE(d, tolerance) << c.at("name") << " class " << k;
      sum += p.probabilities[k];
    }
    EXPECT_NEAR(sum, 1.0, 1e-12) << c.at("name");
    const auto expected_argmax =
        std::max_element(expected.begin(), expected.end()) - expected.begin();
    if (p.label != static_cast<int>(expected_argmax)) ++argmax_mismatches;
    EXPECT_EQ(m.classes()[static_cast<std::size_t>(p.label)], c.at("label").get<std::string>())
        << c.at("name");
  }
  EXPECT_EQ(argmax_mismatches, 0U);
  // Recorded so the measured value can be quoted in docs/EVALUATION.md.
  RecordProperty("parity_cases", static_cast<int>(cases.size()));
  RecordProperty("parity_max_abs_diff", std::to_string(max_diff));
  std::printf("[  PARITY  ] cases=%zu max_abs_probability_diff=%.3e tolerance=%.1e\n",
              cases.size(), max_diff, tolerance);
}

// The committed model and the model embedded in the committed fixture must be the same one.
TEST(Parity, FixtureModelIsTheCommittedModel) {
  const nlohmann::json fixture =
      mstest::load_json(mstest::source_dir() + "/tests/fixtures/parity_cases.json");
  EXPECT_EQ(fixture.at("model"), committed_model());
}
