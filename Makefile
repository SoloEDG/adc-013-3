CXX ?= c++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Werror
SOURCES = src/codec.cpp src/scalar.cpp src/bulk.cpp src/vector.cpp src/consumer.cpp src/service.cpp src/stream_layer.cpp

build:
	mkdir -p build

build/test: $(SOURCES) tests/test.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) tests/test.cpp -o $@

build/test_stream: $(SOURCES) tests/test_stream.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) tests/test_stream.cpp -o $@

build/bench: $(SOURCES) src/bench.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/bench.cpp -o $@

build/bench_layer: $(SOURCES) src/bench_layer.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/bench_layer.cpp -o $@

build/bench_service: $(SOURCES) src/bench_service.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/bench_service.cpp -o $@

build/bench_stream: $(SOURCES) src/bench_stream.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc $(SOURCES) src/bench_stream.cpp -o $@

check: build/test build/test_stream
	./build/test
	./build/test_stream

stream-check: build/test_stream
	./build/test_stream

bench: build/bench
	./build/bench

layer-bench: build/bench_layer
	./build/bench_layer

service-bench: build/bench_service
	./build/bench_service

stream-bench: build/bench_stream
	./build/bench_stream

.PHONY: build check stream-check bench layer-bench service-bench stream-bench
