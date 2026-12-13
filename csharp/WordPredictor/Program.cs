// MODULE 1 (C# part): WORD PREDICTOR
// Uses DSA concepts: List, Recursion, Sorting, Queue, Stack, Dictionary, Trie, DFS.
//  - List<string>  : holds all the words and the suggestions
//  - Recursion     : IsPrefix, FindMatches and MergeSort call themselves
//  - Sorting       : MergeSort puts the suggestions in order

using System;
using System.Collections.Generic;
using System.IO;

class Program
{
    // ---------- 1. LIST: load the words from words.txt ----------
    static List<string> LoadWords()
    {
        string? path = FindWordsFile();
        if (path == null)
        {
            Console.WriteLine("Could not find words.txt. Put it next to Program.cs or in a 'shared' folder.");
            return new List<string>();
        }
        List<string> words = new List<string>();
        foreach (string line in File.ReadAllLines(path))
        {
            string word = line.Trim().ToLower();
            if (word != "") words.Add(word);
        }
        Console.WriteLine($"Loaded {words.Count} words from {path}");
        return words;
    }

    // Walk up from the program's folder until we find words.txt
    static string? FindWordsFile()
    {
        DirectoryInfo? folder = new DirectoryInfo(AppContext.BaseDirectory);
        while (folder != null)
        {
            string a = Path.Combine(folder.FullName, "words.txt");
            string b = Path.Combine(folder.FullName, "shared", "words.txt");
            if (File.Exists(a)) return a;
            if (File.Exists(b)) return b;
            folder = folder.Parent;
        }
        return null;
    }

    // ---------- 2. RECURSION #1: does the word start with the prefix? ----------
    static bool IsPrefix(string prefix, string word, int position)
    {
        if (position == prefix.Length) return true;          // base case: all letters matched
        if (position >= word.Length) return false;           // word is too short
        if (prefix[position] != word[position]) return false; // a letter is different
        return IsPrefix(prefix, word, position + 1);         // recursive step
    }

    // ---------- 3. RECURSION #2: go through the list and collect matches ----------
    static void FindMatches(List<string> words, string prefix, int index, List<string> result)
    {
        if (index == words.Count) return;                    // base case: end of the list
        if (IsPrefix(prefix, words[index], 0))
            result.Add(words[index]);
        FindMatches(words, prefix, index + 1, result);       // recursive step
    }

    // ---------- 4. SORTING + RECURSION #3: merge sort ----------
    // Order: shorter words first, then A to Z.
    static bool Before(string a, string b)
    {
        if (a.Length != b.Length) return a.Length < b.Length;
        return string.CompareOrdinal(a, b) <= 0;
    }

    internal static List<string> MergeSort(List<string> list)   // CHANGED: added "internal"
    {
        if (list.Count <= 1) return list;                    // base case

        int middle = list.Count / 2;
        List<string> left = MergeSort(list.GetRange(0, middle));                    // sort left half
        List<string> right = MergeSort(list.GetRange(middle, list.Count - middle)); // sort right half
        return Merge(left, right);
    }

    static List<string> Merge(List<string> left, List<string> right)
    {
        List<string> merged = new List<string>();
        int i = 0, j = 0;
        while (i < left.Count && j < right.Count)
        {
            if (Before(left[i], right[j])) { merged.Add(left[i]); i++; }
            else { merged.Add(right[j]); j++; }
        }
        while (i < left.Count) { merged.Add(left[i]); i++; }
        while (j < right.Count) { merged.Add(right[j]); j++; }
        return merged;
    }

    // ---------- Put it together ----------
    internal static List<string> Suggest(List<string> words, string prefix)
    {
        List<string> matches = new List<string>();
        FindMatches(words, prefix.ToLower(), 0, matches);
        return MergeSort(matches);
    }

    static void Main()
    {
        Console.WriteLine("=== ASL Translator: Word Predictor ===");
        List<string> words = LoadWords();
        if (words.Count == 0) return;

        // CHANGED: menu now has modes 4 and 5
        Console.Write("1 = type letters, 2 = live from Python, 3 = phrases, 4 = Trie, 5 = speed test: ");
        string? mode = Console.ReadLine()?.Trim();
        if (mode == "2") { LiveMode.Run(words); return; }
        if (mode == "3") { PhraseDemo.Run(); return; }
        if (mode == "4") { TrieDemo.Run(words); return; }
        if (mode == "5") { SpeedTest.Run(); return; }

        Console.WriteLine("Type the first letters of a word (like 'he'). Type 'q' to quit.\n");
        while (true)
        {
            Console.Write("Letters so far: ");
            string? input = Console.ReadLine();
            if (input == null || input.Trim().ToLower() == "q") break;
            input = input.Trim();
            if (input == "") continue;

            List<string> suggestions = Suggest(words, input);
            if (suggestions.Count == 0)
                Console.WriteLine("  No suggestions.");
            else
                Console.WriteLine("  Suggestions: " + string.Join(", ", suggestions));
        }
        Console.WriteLine("Bye!");
    }
}