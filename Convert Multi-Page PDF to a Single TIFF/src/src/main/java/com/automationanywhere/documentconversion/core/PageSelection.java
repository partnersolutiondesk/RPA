package com.automationanywhere.documentconversion.core;

import java.util.BitSet;

final class PageSelection {
    private PageSelection() {}

    static int[] parse(String selection, int pageCount) {
        if (pageCount < 1 || pageCount > 10_000) {
            throw new ConversionException("Supported PDF page count is 1 to 10,000.");
        }
        BitSet selected = new BitSet(pageCount);
        if (selection == null) {
            selected.set(0, pageCount);
        } else {
            if (selection.length() > 50_000) {
                throw new ConversionException("Page selection exceeds 50,000 characters.");
            }
            for (String token : selection.split(",", -1)) {
                String[] endpoints = token.trim().split("-", -1);
                int first = pageNumber(endpoints[0]);
                int last = endpoints.length == 2 ? pageNumber(endpoints[1]) : first;
                if (endpoints.length > 2 || first > last) {
                    throw invalidRange();
                }
                if (last > pageCount) {
                    throw new ConversionException("Requested page range exceeds the total number of PDF pages (" + pageCount + ").");
                }
                selected.set(first - 1, last);
            }
        }
        return selected.stream().toArray();
    }

    private static int pageNumber(String text) {
        String number = text.trim();
        if (!number.matches("[0-9]{1,10}")) {
            throw invalidRange();
        }
        try {
            int page = Integer.parseInt(number);
            if (page > 0) {
                return page;
            }
        } catch (NumberFormatException invalid) {
            throw new ConversionException("Page number exceeds the supported integer range.", invalid);
        }
        throw invalidRange();
    }

    private static ConversionException invalidRange() {
        return new ConversionException("Invalid page range. Enter one-based page numbers or ranges, for example 1-3,5,8-10.");
    }
}
