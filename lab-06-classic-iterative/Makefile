CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -pedantic
SRC      := lab-06-classic-iterative.cpp
BIN      := build/lab6

.PHONY: all run quick plots clean

all: $(BIN)

$(BIN): $(SRC)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $<

# Основной расчёт (n = 12, m = 5) и доп. эксперименты, вывод в results/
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
