CXX ?= c++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Werror
SOURCES = src/codec.cpp src/scalar.cpp src/bulk.cpp src/vector.cpp src/consumer.cpp src/service.cpp

build:
	mkdir -p build

build/test: $(SOURCES) tests/test.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) tests/test.cpp -o $@

build/bench: $(SOURCES) src/bench.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/bench.cpp -o $@

build/bench_layer: $(SOURCES) src/bench_layer.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/bench_layer.cpp -o $@

build/bench_service: $(SOURCES) src/bench_service.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/bench_service.cpp -o $@

check: build/test
	./build/test

bench: build/bench
	./build/bench

layer-bench: build/bench_layer
	./build/bench_layer

service-bench: build/bench_service
	./build/bench_service

.PHONY: build check bench layer-bench service-bench
