CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra -pedantic
SRC      := lab-07-conjugate-gradient.cpp
BIN      := build/lab7

# Привязка потоков: не более одного потока на физическое ядро, пока p <= числа ядер
OMP_ENV  := OMP_PLACES=cores OMP_PROC_BIND=spread

.PHONY: all run quick plots clean

all: $(BIN)

$(BIN): $(SRC)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $<

# Основной расчёт и замеры для p = 1..12, результаты в results/
run: $(BIN)
	$(OMP_ENV) ./$(BIN) | tee results/output.txt

# Без замеров для разного числа потоков
quick: $(BIN)
	$(OMP_ENV) ./$(BIN) --quick

# Графики в img/ по данным из results/
plots:
	python3 plot.py

clean:
	rm -rf build
