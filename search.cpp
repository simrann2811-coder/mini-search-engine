// Mini search engine: inverted index with TF-IDF ranking (C++17)
#include <algorithm>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

std::vector<std::string> tokenize(const std::string& text) {
    static const std::unordered_set<std::string> stop = {
        "a","an","and","are","as","be","by","for","from","in","is",
        "it","of","on","or","that","the","to","with"};
    std::vector<std::string> out;
    std::string word;
    for (size_t i = 0; i <= text.size(); ++i) {
        unsigned char c = i < text.size() ? text[i] : ' ';
        if (std::isalnum(c)) word += static_cast<char>(std::tolower(c));
        else if (!word.empty()) {
            if (!stop.count(word)) out.push_back(word);
            word.clear();
        }
    }
    return out;
}

class SearchEngine {
    // term -> (document id -> count)
    std::unordered_map<std::string, std::unordered_map<int, int>> index;
    std::vector<std::string> names;
    std::vector<size_t> lengths;
public:
    using Result = std::pair<double, std::string>;

    void add(const std::string& name, const std::string& text) {
        int id = static_cast<int>(names.size());
        auto tokens = tokenize(text);
        names.push_back(name);
        lengths.push_back(tokens.size());
        for (const auto& t : tokens) ++index[t][id];
    }

    std::vector<Result> search(const std::string& query, size_t limit = 5) const {
        auto tokens = tokenize(query);
        std::unordered_map<int, double> scores;
        for (const auto& term : std::set<std::string>(tokens.begin(), tokens.end())) {
            auto it = index.find(term);
            if (it == index.end()) continue;
            double idf = std::log(double(names.size()) / it->second.size()) + 1;
            for (auto [id, count] : it->second)
                scores[id] += double(count) / lengths[id] * idf;
        }
        std::vector<Result> results;
        for (auto [id, s] : scores) results.push_back({s, names[id]});
        size_t n = std::min(limit, results.size());
        std::partial_sort(results.begin(), results.begin() + n, results.end(),
            [](const Result& a, const Result& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
        results.resize(n);
        return results;
    }
    size_t size() const { return names.size(); }
};

void test() {
    SearchEngine e;
    e.add("a", "apple apple banana");
    e.add("b", "apple cherry grape");
    assert(e.search("apple")[0].second == "a");
    assert(e.search("CHERRY!")[0].second == "b");
    assert(e.search("mango").empty());
    assert(e.search("the").empty());
    std::puts("All 4 tests passed");

    using clock = std::chrono::steady_clock;
    std::mt19937 rng(42);
    auto word = [&] { return "w" + std::to_string(rng() % 20000); };
    SearchEngine big;
    auto start = clock::now();
    for (int d = 0; d < 10000; ++d) {
        std::string s;
        for (int w = 0; w < 200; ++w) s += word() + " ";
        big.add("doc" + std::to_string(d), s);
    }
    std::printf("Indexed 10,000 docs in %.2f s\n",
        std::chrono::duration<double>(clock::now() - start).count());
    start = clock::now();
    size_t found = 0;
    for (int i = 0; i < 1000; ++i) found += big.search(word() + " " + word()).size();
    std::printf("Average query: %.3f ms (%zu results)\n",
        std::chrono::duration<double>(clock::now() - start).count(), found);
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--test") { test(); return 0; }
    std::string folder = argc > 1 ? argv[1] : "docs";
    if (!std::filesystem::is_directory(folder)) {
        std::cerr << "Folder not found: " << folder << "\n";
        return 1;
    }
    SearchEngine engine;
    for (const auto& f : std::filesystem::recursive_directory_iterator(folder)) {
        if (f.path().extension() != ".txt") continue;
        std::ifstream in(f.path());
        engine.add(f.path().filename().string(),
                   std::string(std::istreambuf_iterator<char>(in), {}));
    }
    std::cout << "Indexed " << engine.size() << " documents. Empty line to quit.\n";
    std::string query;
    while (std::cout << "search> " && std::getline(std::cin, query) && !query.empty()) {
        auto results = engine.search(query);
        if (results.empty()) std::cout << "No matches.\n";
        for (const auto& [score, name] : results) std::printf("%.3f  %s\n", score, name.c_str());
    }
}
