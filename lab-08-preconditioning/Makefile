CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -Wall -Wextra -pedantic
SRC      := lab-08-preconditioning.cpp
BIN      := build/lab8

.PHONY: all run quick plots clean

all: $(BIN)

$(BIN): $(SRC)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $<

# Основной расчёт и эксперимент с масштабированной матрицей, вывод в results/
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
