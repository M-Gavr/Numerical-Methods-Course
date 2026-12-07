CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -Wall -Wextra -pedantic
SRC      := lab-05-tridiagonal.cpp
BIN      := build/lab5

.PHONY: all run quick plots clean

all: $(BIN)

$(BIN): $(SRC)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $<

# Основной расчёт (N+1 = 2000, m = 5, k = 3) и зависимость от N, вывод в results/
run: $(BIN)
	./$(BIN) | tee results/output.txt

# Только основной расчёт
quick: $(BIN)
	./$(BIN) --quick

# Графики в img/ по данным из results/
plots:
	python3 plot.py

clean:
	rm -rf build
