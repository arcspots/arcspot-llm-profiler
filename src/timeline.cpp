#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>

#include "report.hpp"

namespace arcspot {
namespace {

constexpr double kWidth = 1000;
constexpr double kPlotLeft = 190;
constexpr double kPlotRight = 976;
constexpr double kLaneHeight = 26;
constexpr double kBarHeight = 16;
constexpr std::size_t kDecodeSteps = 4;

struct Lane {
    std::string name;
    const char * color;
};
const std::vector<Lane> kLanes = {
    {"CPU compute", "#257de0"}, {"GPU submit", "#f2a600"}, {"GPU wait", "#6a4ce2"},
    {"Transfer", "#00b894"},    {"Sampling", "#ee7fac"},   {"GPU busy (at most)", "#f47230"},
};

std::string escape(const std::string & text) {
    std::string out;
    for (const char c : text) {
        if (c == '&') out += "&amp;";
        else if (c == '<') out += "&lt;";
        else if (c == '>') out += "&gt;";
        else out += c;
    }
    return out;
}

// A round distance between ticks that gives four to nine of them.
double tick_distance(double span) {
    const double power = std::pow(10, std::floor(std::log10(span / 4)));
    const double ratio = span / 4 / power;
    return power * (ratio >= 5 ? 5 : ratio >= 2 ? 2 : 1);
}

class Panel {
public:
    Panel(std::ostringstream & out, double top, const Phase & range)
        : out_(out), top_(top), start_(range.start_ns), length_(range.end_ns - range.start_ns) {}

    static double height() { return 34 + kLaneHeight * static_cast<double>(kLanes.size()) + 34; }

    void frame(const std::string & title) {
        out_ << "<text x=\"24\" y=\"" << top_ + 14 << "\" class=\"title\">" << escape(title)
             << "</text>\n";
        const double bottom = lane_top(kLanes.size());
        const double span_ms = static_cast<double>(length_) / 1e6;
        const double tick = tick_distance(span_ms);
        for (int i = 0; i * tick <= span_ms * 1.0001; ++i) {
            const double x = kPlotLeft + i * tick / span_ms * (kPlotRight - kPlotLeft);
            out_ << "<line x1=\"" << x << "\" x2=\"" << x << "\" y1=\"" << lane_top(0) << "\" y2=\""
                 << bottom << "\" stroke=\"#e7e7e7\"/>\n";
            out_ << "<text x=\"" << x << "\" y=\"" << bottom + 16 << "\" class=\"tick\">"
                 << std::setprecision(tick >= 1 ? 0 : tick >= 0.1 ? 1 : 3) << i * tick
                 << std::setprecision(2) << " ms</text>\n";
        }
        for (std::size_t i = 0; i < kLanes.size(); ++i) {
            out_ << "<text x=\"24\" y=\"" << lane_top(i) + 17 << "\" class=\"label\">"
                 << kLanes[i].name << "</text>\n";
        }
    }

    void bar(std::size_t lane, std::int64_t start, std::int64_t end, const std::string & detail) {
        const auto from = std::max(start, start_);
        const auto to = std::min(end, start_ + length_);
        if (to <= from) {
            return;
        }
        const double width = std::max(0.75, position(to) - position(from));
        out_ << "<rect x=\"" << position(from) << "\" y=\"" << lane_top(lane) + 5 << "\" width=\""
             << width << "\" height=\"" << kBarHeight << "\" fill=\"" << kLanes[lane].color
             << "\"><title>" << escape(detail) << ": " << static_cast<double>(end - start) / 1e6
             << " ms</title></rect>\n";
    }

    void divider(std::int64_t at) {
        out_ << "<line x1=\"" << position(at) << "\" x2=\"" << position(at) << "\" y1=\""
             << lane_top(0) << "\" y2=\"" << lane_top(kLanes.size())
             << "\" stroke=\"#666666\" stroke-dasharray=\"3 3\"/>\n";
    }

private:
    double lane_top(std::size_t lane) const {
        return top_ + 26 + kLaneHeight * static_cast<double>(lane);
    }
    double position(std::int64_t time) const {
        return kPlotLeft + static_cast<double>(time - start_) / static_cast<double>(length_) *
                               (kPlotRight - kPlotLeft);
    }

    std::ostringstream & out_;
    double top_;
    std::int64_t start_;
    std::int64_t length_;
};

}  // namespace

std::string timeline_svg(const Repetition & repetition, const std::string & subtitle) {
    const auto steps = std::min(kDecodeSteps, repetition.steps.size());
    const double height = 66 + 2 * Panel::height();

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(2);
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 " << kWidth << ' ' << height
        << "\" font-family=\"system-ui, -apple-system, 'Segoe UI', sans-serif\">\n"
        << "<style>.head{font-size:18px;font-weight:600;fill:#191919}"
           ".title{font-size:14px;font-weight:600;fill:#191919}"
           ".label{font-size:13px;fill:#191919}"
           ".tick{font-size:11px;fill:#666666;text-anchor:middle}"
           ".note{font-size:12px;fill:#666666}</style>\n"
        << "<rect width=\"" << kWidth << "\" height=\"" << height << "\" fill=\"#ffffff\"/>\n"
        << "<text x=\"24\" y=\"30\" class=\"head\">Inference timeline</text>\n"
        << "<text x=\"24\" y=\"50\" class=\"note\">" << escape(subtitle) << "</text>\n";

    const auto draw = [&](double top, const Phase & range, const std::string & title) {
        Panel panel(out, top, range);
        panel.frame(title);
        for (const auto & span : repetition.trace.spans) {
            panel.bar(static_cast<std::size_t>(span.activity), span.start_ns, span.end_ns,
                      std::string(activity_name(span.activity)) + " (" + span.device + ")");
        }
        for (const auto & window : repetition.trace.gpu_windows) {
            panel.bar(kLanes.size() - 1, window.start_ns, window.end_ns,
                      "GPU busy (" + window.device + ")");
        }
        return panel;
    };

    draw(72, repetition.prefill, "Prefill");
    if (steps > 0) {
        const Phase range{repetition.steps.front().start_ns, repetition.steps[steps - 1].end_ns};
        auto panel = draw(72 + Panel::height(), range,
                          "First " + std::to_string(steps) + " decode steps (dashed lines separate them)");
        for (std::size_t i = 1; i < steps; ++i) {
            panel.divider(repetition.steps[i].start_ns);
        }
    }
    out << "</svg>\n";
    return out.str();
}

}  // namespace arcspot
