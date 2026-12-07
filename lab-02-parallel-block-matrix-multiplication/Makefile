CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra -pedantic
SRC      := lab-02-parallel-block-matrix-multiplication.cpp
BIN      := build/lab2

# Привязка потоков: не более одного потока на физическое ядро, пока p <= числа ядер
OMP_ENV  := OMP_PLACES=cores OMP_PROC_BIND=spread

.PHONY: all run quick plots clean

all: $(BIN)

$(BIN): $(SRC)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $<

# Полный эксперимент, результаты в results/
run: $(BIN)
	$(OMP_ENV) ./$(BIN) | tee results/output.txt

# Сокращённый эксперимент для быстрой проверки
quick: $(BIN)
	$(OMP_ENV) ./$(BIN) --quick

# Графики в img/ по данным из results/
plots:
	python3 plot.py

clean:
	rm -rf build
